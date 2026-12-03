#!/usr/bin/env python3
"""Run frozen GraspNet with a trained affordance adapter on an NPZ cloud."""

from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import torch

from models.adapter import AffordanceGraspNet, decode_best
from dataset.laso_dataset import metricize_points, load_npz
from utils.geometry_cost import GeometryCost

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', required=True, help='NPZ with points and affordance arrays')
    parser.add_argument('--adapter_ckpt', required=True)
    parser.add_argument('--graspnet_ckpt', default=None)
    parser.add_argument('--output', required=True)
    parser.add_argument('--diameter_m', type=float, default=None,
        help='Required for normalized LASO input; omit when points are already in metres',
    )
    parser.add_argument('--max-seeds', type=int, default=128)
    parser.add_argument('--pool-views', type=int, default=5)
    parser.add_argument('--eval-views', type=int, default=1)
    parser.add_argument('--topk', type=int, default=50)
    parser.add_argument('--device', default='cuda:0')
    args = parser.parse_args()

    device = torch.device(args.device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA was requested but is unavailable')
    state = torch.load(args.adapter_ckpt, map_location='cpu', weights_only=False)
    graspnet_ckpt = Path(args.graspnet_ckpt or state['base_graspnet']['checkpoint'])
    if not graspnet_ckpt.is_file():
        raise FileNotFoundError(
            f'Frozen GraspNet checkpoint not found: {graspnet_ckpt}; pass --base-checkpoint'
        )
    points, affordance = load_npz(args.input)
    
    if len(points) < 2048:
        raise ValueError('GraspNet requires at least 2,048 input points')
    if args.diameter_m is not None:
        points = metricize_points(points, args.diameter_m)

    model = AffordanceGraspNet(checkpoint=graspnet_ckpt, **state['adapter_config']).to(device)
    model.load_adapter_state_dict(state['adapter_state_dict'])
    model.eval()
    xyz = torch.from_numpy(points)[None].to(device)
    aff = torch.from_numpy(affordance)[None].to(device).clamp(0.0, 1.0)
    geometry_cfg = state['config']['geometry']
    geometry_cost = GeometryCost(**geometry_cfg)

    with torch.no_grad():
        output = model(
            xyz,
            aff,
            pool_views=args.pool_views,
            eval_views=args.eval_views,
            max_seeds=args.max_seeds,
        )
        _, valid = geometry_cost.compute(output, xyz, aff)
        rows = decode_best(output, valid, topk=args.topk)[0].cpu().numpy()

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_path,
        grasps=rows.astype(np.float32),
        points=points,
        affordance=affordance,
        adapter_checkpoint=np.asarray(str(Path(args.adapter_ckpt).resolve())),
        base_checkpoint=np.asarray(str(graspnet_ckpt.resolve())),
        score_semantics=np.asarray('adapter ranking logit; not grasp success probability'),
    )
    print(f'wrote {len(rows)} valid ranked candidates to {output_path}')


if __name__ == '__main__':
    main()
