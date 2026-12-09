"""Frozen GraspNet-baseline plus a small affordance-conditioning adapter.

Only ``aff_encoder``, ``view_adapter``, and ``rotation_adapter`` are trainable.
The adapter re-ranks candidates produced by the frozen baseline; it does not
learn grasp geometry from LASO or replace the GraspNet checkpoint.

The default geometry is a GraspNet-style box proxy, NOT OpenArm.
"""
import math
import torch
from torch import nn, tensor
from models.graspnet import GraspNet
from pointnet2.pointnet2_utils import furthest_point_sample
from utils.loss_utils import (generate_grasp_views, batch_viewpoint_params_to_matrix,
                        GRASP_MAX_WIDTH, GRASP_MAX_TOLERANCE)

def gather_seeds(x: torch.Tensor, idx: torch.Tensor):
    # x: B,N,C; idx: B,S
    return x.gather(1, idx[..., None].expand(-1, -1, x.shape[-1]))

class AffordanceEncoder(nn.Module):
    def __init__(self, dim=64, neighbors=64):
        super().__init__()
        self.neighbors = neighbors
        self.local = nn.Sequential(nn.Linear(4, 64), nn.ReLU(),
                                   nn.Linear(64, dim), nn.ReLU())
        self.global_net = nn.Sequential(nn.Linear(4, 64), nn.ReLU(),
                                        nn.Linear(64, dim), nn.ReLU())
        self.fuse = nn.Sequential(nn.Linear(2*dim, dim), nn.ReLU())

    def forward(self, xyz, aff, seed):
        # Local neighborhood is centered at each actual GraspNet seed.
        with torch.no_grad():
            idx = torch.cdist(seed, xyz).topk(
                min(self.neighbors, xyz.shape[1]), largest=False).indices
        b = torch.arange(xyz.shape[0], device=xyz.device)[:, None, None]
        rel = (xyz[b, idx] - seed[:, :, None]) / 0.05
        local = self.local(torch.cat([rel, aff[b, idx]], -1)).amax(2)
        centered = (xyz - xyz.mean(1, keepdim=True)) / 0.1
        global_f = self.global_net(torch.cat([centered, aff], -1)).amax(1)
        return self.fuse(torch.cat([local, global_f[:, None].expand_as(local)], -1))


def zero_last(module):
    nn.init.zeros_(module[-1].weight)
    nn.init.zeros_(module[-1].bias)
    return module


class AffordanceGraspNet(nn.Module):
    """
    view_adapter:
        A MLP that produce residual score from GraspNet's ApproachNet. 
    """
    def __init__(
        self, 
        checkpoint=None, 
        num_view=300, 
        num_angle=12,
        num_depth=4, 
        aff_dim=64
    ):
        super().__init__()
        self.num_angle, self.num_depth = num_angle, num_depth

        self.graspnet = GraspNet(
            num_view=num_view,
            num_angle=num_angle, 
            num_depth=num_depth,
            is_training=False
        )
        
        if checkpoint is not None:
            ckpt = torch.load(checkpoint, map_location='cpu')
            self.graspnet.load_state_dict(ckpt.get('model_state_dict', ckpt))
        self.graspnet.requires_grad_(False).eval()
        
        self.register_buffer("views", generate_grasp_views(num_view))
        
        self.aff_encoder = AffordanceEncoder(aff_dim)

        self.view_adapter = zero_last(
            nn.Sequential(
                nn.Linear(256+aff_dim, 128), 
                nn.ReLU(),
                nn.Linear(128, num_view)
            )
        )

        self.rotation_adapter = zero_last(
            nn.Sequential(
                nn.Conv2d(256+aff_dim+3, 128, 1), 
                nn.ReLU(),
                nn.Conv2d(128, num_angle, 1)
            )
        )

    @property
    def adapter_modules(self):
        """Modules that are optimized and stored in adapter-only checkpoints."""
        return {
            'aff_encoder': self.aff_encoder,
            'view_adapter': self.view_adapter,
            'rotation_adapter': self.rotation_adapter,
        }

    def adapter_parameters(self):
        """Yield adapter parameters without any frozen GraspNet parameters."""
        for module in self.adapter_modules.values():
            yield from module.parameters()

    def adapter_state_dict(self):
        """Return a checkpoint payload that excludes the GraspNet weights."""
        state = {}
        for name, module in self.adapter_modules.items():
            state.update({f'{name}.{key}': value for key, value in module.state_dict().items()})
        return state

    def load_adapter_state_dict(self, state, strict=True):
        """Load an adapter-only state dictionary."""
        expected_prefixes = tuple(f'{name}.' for name in self.adapter_modules)
        unexpected = [key for key in state if not key.startswith(expected_prefixes)]
        if unexpected and strict:
            raise RuntimeError(f'Unexpected adapter keys: {unexpected}')
        for name, module in self.adapter_modules.items():
            prefix = f'{name}.'
            child_state = {
                key[len(prefix):]: value for key, value in state.items()
                if key.startswith(prefix)
            }
            module.load_state_dict(child_state, strict=strict)

    def train(self, mode=True):
        super().train(mode)
        self.graspnet.eval()
        return self

    def forward(
        self, 
        xyz: torch.Tensor, 
        aff: torch.Tensor,
        pool_views:int=5, 
        eval_views=None, 
        max_seeds:int=128,
    ):
        """xyz B,N,3 in meters; aff B,N,1. Train with eval_views=None.
        Inference may set eval_views=1 to crop only the best adapted view in pool.
        Returns tensors B,S,V,A,D (pose tensors have trailing coordinates).

        Parameters
        ----------
        xyz: torch.Tensor 
            float tensor of shape (B, 2048, 3). point cloud data in meters.
        aff: torch.Tensor
            float tensor of shape (B, 2048) or (B, 2048, 1). affordance score (0,1) for each point.
        pool_views: int
            number of views to be evaluated. this parameter affect runtime memory. large value requires more memory.
        eval_views: int
            number of views during evaluation. by default eval_views=1 during inference and eval_views=None during training
        max_seeds: int
            number of seed to be evaluated. this parameter affect runtime memory. large value requires more memory.

        Returns
        -------
        endpoints: dict
        """
        endpoints = {}
        endpoints["point_clouds"] = xyz
        
        if aff.ndim == 2:
            aff = aff.unsqueeze(-1)

        # ---------------------------------------
        # get predictions from GraspNet 1st Stage
        # ---------------------------------------

        with torch.no_grad():
            endpoints = self.graspnet.view_estimator(endpoints)
            seed = endpoints['fp2_xyz'] # (B, K, 3)
            seed_idx = endpoints["fp2_inds"] # original cloud indices (B, K)
            feat = endpoints['fp2_features'].transpose(1, 2) # (B, D, K) -> (B, K, D)
            view_score = endpoints['view_score'] # (B, K, 300)
            objness_score = endpoints['objectness_score'].argmax(1).bool() # (B, K)
            if max_seeds is not None and max_seeds < seed.shape[1]:
                idx = view_score.amax(-1).masked_fill(~objness_score, -torch.inf).topk(max_seeds).indices
                seed, feat, view_score = [gather_seeds(t, idx) for t in (seed, feat, view_score)]
                objness_score = objness_score.gather(1, idx)
                seed_idx = seed_idx.gather(1, idx)
            else:
                idx = torch.arange(seed.shape[1], device=xyz.device)[None].expand(seed.shape[0], -1)
        # -------------------------
        # get combined view scores
        # -------------------------
        
        aff_feat = self.aff_encoder(xyz, aff, seed)
        view_delta = self.view_adapter(torch.cat([feat, aff_feat], -1)) # get predicted residual view score from adapter
        adapted = view_score + view_delta

        view_idx = view_score.topk(min(pool_views, view_score.shape[-1]), dim=-1).indices

        if eval_views is not None:
            if self.training:
                raise ValueError('Do not hard-select adapted views during training')
            rank = adapted.gather(-1, view_idx).topk(min(eval_views, view_idx.shape[-1]), dim=-1).indices
            view_idx = view_idx.gather(-1, rank)
        
        view_logits = adapted.gather(-1, view_idx)

        B, S, V = view_idx.shape
        A, D = self.num_angle, self.num_depth

        stage2 = self.graspnet.grasp_generator
        
        outputs = {k: [] for k in ('quality', 'angle_logits', 'width', 'raw_width', 'rotation', 'rotation_delta')}
        
        for v in range(V):
            with torch.no_grad():
                direction = -self.views[view_idx[:, :, v]] 
                r0 = batch_viewpoint_params_to_matrix(direction.reshape(-1, 3),
                            xyz.new_zeros(B*S)).reshape(B,S,3,3)
                crop = stage2.crop(seed.contiguous(), xyz.contiguous(), r0.contiguous())
                pred = stage2.operation(crop, {})
                pred = stage2.tolerance(crop, pred)
                # B,A,S,D -> B,S,A,D
                quality = (pred['grasp_score_pred'] * pred['grasp_tolerance_pred'] / GRASP_MAX_TOLERANCE).permute(0,2,1,3)
                angle_logits = pred['grasp_angle_cls_pred'].permute(0,2,1,3)
                raw_width = (1.2*pred['grasp_width_pred']).permute(0,2,1,3)
                width = raw_width.clamp(0, GRASP_MAX_WIDTH)
                angle = torch.arange(A, device=xyz.device, dtype=xyz.dtype)*math.pi/A
                dirs = direction[:,:,None,:].expand(B,S,A,3).reshape(-1,3)
                angles = angle[None,None].expand(B,S,A).reshape(-1)
                rotation = batch_viewpoint_params_to_matrix(dirs, angles).reshape(B,S,A,3,3)
                rotation = rotation[:,:,:,None].expand(B,S,A,D,3,3)
            cond = torch.cat([aff_feat, direction], -1).transpose(1,2)[...,None].expand(-1,-1,-1,D)
            delta = self.rotation_adapter(torch.cat([crop, cond],1)).permute(0,2,1,3)
            for key, value in zip(outputs, (quality, angle_logits, width, raw_width, rotation, delta)):
                outputs[key].append(value)
        out = {k: torch.stack(v, dim=2) for k,v in outputs.items()}
        shape = (B,S,V,A,D)
        out.update(
            translation=seed[:,:,None,None,None,:].expand(*shape,3),
            depth=((torch.arange(D,device=xyz.device,dtype=xyz.dtype)+1)*0.01).view(1,1,1,1,D).expand(shape),
            objectness=objness_score[:,:,None,None,None].expand(shape),
            view_index=view_idx, 
            seed_index=idx,
            view_logits=view_logits, 
            view_delta=view_delta
        )
        # A simple additive joint policy. The weights are design choices,
        # not calibrated probabilities or an exact reproduction of pred_decode.
        out['logits'] = (view_logits[...,None,None] + out['quality']
                         + out['angle_logits'].log_softmax(dim=3)
                         + out['rotation_delta'])
        return out

@torch.no_grad()
def decode_best(out, valid, topk=10):
    """List of B tensors (K,17) in standard GraspNet format. Score is
    adapted ranking logit, not grasp success probability. Apply NMS if needed."""
    results = []
    for b in range(valid.shape[0]):
        ids = valid[b].flatten().nonzero(as_tuple=True)[0]
        if ids.numel() == 0:
            results.append(out['logits'].new_empty((0, 17)))
            continue
        scores = out['logits'][b].flatten()[ids]
        scores, order = scores.topk(min(topk, ids.numel()))
        ids = ids[order]
        def get(k, tail): return out[k][b].reshape(-1,tail)[ids]
        results.append(torch.cat([scores[:,None],get('width',1),
            scores.new_full((len(ids),1),0.02),get('depth',1),get('rotation',9),
            get('translation',3),scores.new_full((len(ids),1),-1)],-1))
    return results
