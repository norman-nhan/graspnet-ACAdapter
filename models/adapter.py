"""Frozen GraspNet-baseline plus a small affordance-conditioning adapter.

Only ``aff_encoder``, ``view_adapter``, and ``rotation_adapter`` are trainable.
The adapter re-ranks candidates produced by the frozen baseline; it does not
learn grasp geometry from LASO or replace the GraspNet checkpoint.

The default geometry is a GraspNet-style box proxy, NOT OpenArm.
"""
import logging
import math
import torch
from torch import chunk, nn
from models.graspnet import GraspNet
from models.backbone import Pointnet2Backbone
from utils.loss_utils import (generate_grasp_views, batch_viewpoint_params_to_matrix,
                        GRASP_MAX_WIDTH, GRASP_MAX_TOLERANCE)

GRASPNET_FEAT_DIM = 256

def gather_seeds(x: torch.Tensor, idx: torch.Tensor):
    # x: B,N,C; idx: B,S
    return x.gather(1, idx[..., None].expand(-1, -1, x.shape[-1]))

def zero_last(module):
    nn.init.zeros_(module.net[-1].weight)
    nn.init.zeros_(module.net[-1].bias)
    return module

class AffordanceEncoder(nn.Module):
    """Encode affordance
    
    Parameters
    ----------
    dim: int
        feature dimension of affordance
    """
    def __init__(self, dim=64):
        super().__init__()
        self.backbone = Pointnet2Backbone(input_feature_dim=1)
        self.projection = nn.Sequential(
            nn.Linear(256, dim),
            nn.ReLU()
        )

    def forward(self, xyz, aff) -> torch.Tensor:
        """
        Parameters
        ----------
        xyz: torch.Tensor
            Input point cloud (B, N, 3) in meters.

        aff: torch.Tensor
            Point-wise affordance scores (B, N, 1).

        Returns
        -------
        aff_feat: torch.Tensor
            Seed-wise affordance features (B, K, dim).
        """

        x = torch.cat([xyz, aff], dim=-1) # (B, N, 4)
        features, aff_seed, endpoints = self.backbone(x) # (B, 256, K)
        features = features.transpose(1, 2)# (B, K, 256)
        return self.projection(features) # (B, K, dim)

class ResidualMLP(nn.Module):
    def __init__(
        self,
        input_dim,
        out_dim,
        hidden_dim=128,
    ):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, out_dim)
        )

    def forward(self, x) -> torch.Tensor:
        return self.net(x)

class ResidualConv2d(nn.Module):
    def __init__(
        self,
        input_dim,
        out_dim,
        hidden_dim=128,
        kernel_size=1,
    ):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(input_dim, hidden_dim, kernel_size),
            nn.ReLU(),
            nn.Conv2d(hidden_dim, out_dim, kernel_size)
        )
    
    def forward(self, x) -> torch.Tensor:
        return self.net(x)
    
class AffordanceGraspNet(nn.Module):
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
        
        self.aff_encoder = AffordanceEncoder(dim=aff_dim)
        fused_dim = GRASPNET_FEAT_DIM + aff_dim
        self.seed_adapter = ResidualMLP(input_dim=fused_dim, out_dim=1) # predict seed score
        self.view_adapter = zero_last(ResidualMLP(input_dim=fused_dim, out_dim=num_view))
        self.rotation_adapter = zero_last(ResidualConv2d(input_dim=fused_dim + 3, out_dim=num_angle))

        self.register_buffer("views", generate_grasp_views(num_view))

    @property
    def adapter_modules(self):
        """Modules that are optimized and stored in adapter-only checkpoints."""
        return {
            'aff_encoder': self.aff_encoder,
            'view_adapter': self.view_adapter,
            'rotation_adapter': self.rotation_adapter,
            'seed_adapter': self.seed_adapter,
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
        chunk_size: int = 1024,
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
        
        endpoints["affordance"] = aff

        # ---------------------------------------
        # 1. Get predictions from GraspNet 1st Stage
        # ---------------------------------------

        with torch.no_grad():
            """
            GraspNet Stage 1's outs description:
            
            From N points K is the number of seeds (points) chosen by GraspNet 1st module.
            D is the feature dimension = 256.
            300 is the number of generated views per seed.
            Both 300 and 256 is fixed to GraspNet checkpoint and cannot be changed.
            """
            # GraspNet pass args in a dict. Be careful when passing dict because it is mutable!
            stage1_outs = self.graspnet.view_estimator(endpoints.copy()) 
            seed = stage1_outs['fp2_xyz'] # (B, K, 3)
            feat = stage1_outs['fp2_features'].transpose(1, 2) # (B, D=256, K) -> (B, K, D)
            view_score = stage1_outs['view_score'] # (B, K, 300)
            objness_score = stage1_outs['objectness_score'].argmax(1).bool() # (B, K)
            
            endpoints["stage1_outs"] = stage1_outs
        
        # -------------------------
        # 2. Adaptation Stage
        # -------------------------
        
        aff_feat = self.aff_encoder(xyz, aff) # trainable aff feat (B, K, aff_dim)
        fused_feat = torch.cat([feat, aff_feat], dim=-1) # fused feat (B, K, 256 + aff_dim)

        # -----------------------------------
        # 2.1. Predict seed score
        # -----------------------------------
    
        seed_logits = self.seed_adapter(fused_feat).squeeze(-1) # (B, K)
        seed_score = torch.sigmoid(seed_logits) # apply sigmoid to get seed score

        # -----------------------------------
        # 2.2. Adapt view score
        # -----------------------------------
        view_delta = self.view_adapter(fused_feat)
        adapt_view_score = view_score + view_delta # (B, K, 300)

        endpoints.update({
            "seed_xyz": seed,
            "seed_score": seed_score,
            "objectness_mask": objness_score,
            "view_score": view_score,
            "view_delta": view_delta,
            "adapt_view_score": adapt_view_score, # adapt = view score + view delta
        })        

        logging.debug("Is view score and adapt view score close? %s", torch.allclose(view_score, adapt_view_score))
        
        # ------------------------
        # 3. Select topk views
        # ------------------------
        # View should be selected from high score seed -> high score view but seed score is just initialized so cannot do that for now.
        # NOT IMPLEMENTED YET. USE ALL SEED AND VIEW FOR NOW
        B, K, V = adapt_view_score.shape
        
        # ---------------------------
        # 4. Generate view rotations
        # ---------------------------
        
        # Generate rotation matrices for all 300 views
        view_rot = batch_viewpoint_params_to_matrix( # (V, 3, 3)
            batch_towards=-self.views,
            batch_angle=torch.zeros(
                V,
                device=seed.device,
                dtype=seed.dtype
            )
        )
        endpoints.update({
            "view_xyz": self.views,
            "view_rot": view_rot,
        })

        # -----------------------------------
        # 5. Get GraspNet Stage 2 prediction
        # -----------------------------------
        with torch.no_grad():
            stage2_outs = self.evaluate_all_views(stage1_outs=stage1_outs.copy(), chunk_size=chunk_size)
        endpoints['stage2_outs'] = stage2_outs

        return endpoints
    
    @torch.no_grad()
    def evaluate_all_views(
        self,
        stage1_outs,
        chunk_size=1024
    ):
        seed = stage1_outs["fp2_xyz"]

        B, K, _ = seed.shape
        V = self.views.shape[0]

        view_rot = batch_viewpoint_params_to_matrix(
            batch_towards=-self.views,
            batch_angle=seed.new_zeros(V)
        )

        outputs = {
            "grasp_score_pred": [],
            "grasp_angle_cls_pred": [],
            "grasp_width_pred": [],
            "grasp_tolerance_pred": [],
        }

        for start in range(0, K * V, chunk_size):
            end = min(start + chunk_size, K * V)
            pair_inds = torch.arange(start, end, device=seed.device)
            seed_inds = pair_inds // V
            view_inds = pair_inds % V

            chunk_seed = seed[:, seed_inds, :] # (B, C, 3)
            chunk_rot = view_rot[view_inds]
            chunk_rot = chunk_rot.unsqueeze(0).expand(B, -1, -1, -1).contiguous() # (B, C, 3, 3)

            stage2_inputs = stage1_outs.copy()
            stage2_inputs.update({
                "fp2_xyz": chunk_seed.contiguous(),
                "grasp_top_view_rot": chunk_rot,
            })

            stage2_outs = self.graspnet.grasp_generator(stage2_inputs)

            for key in outputs:
                outputs[key].append(stage2_outs[key])

        for key in outputs:
            pred = torch.cat(outputs[key], dim=2) # (B, A, K*V, D)
            pred = pred.reshape(B, self.num_angle, K, V, self.num_depth)
            outputs[key] = pred.permute(0, 2, 3, 1, 4).contiguous() # (B, K, V, A, D)

        return outputs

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
