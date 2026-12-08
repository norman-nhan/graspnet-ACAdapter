#!/usr/bin/env python3
"""Visualize adapter-ranked grasps over an affordance-colored point cloud."""

from __future__ import annotations

import argparse
import numpy as np
import open3d as o3d
from matplotlib import colormaps
from graspnetAPI import GraspGroup
from open3d.visualization import rendering
from dataset.laso_dataset import metricize_points


def rescale_affordance(
    affordance: np.ndarray,
    percentile: float = 95.0,
    cmap: str = "turbo",
) -> np.ndarray:
    """Rescale affordance values for better visualization."""

    affordance = np.asarray(affordance, dtype=np.float64).reshape(-1)

    # Check for invalid values
    if not np.isfinite(affordance).all():
        raise ValueError("Affordance contains NaN or infinity")

    # Normalize affordance
    scale = max(float(np.percentile(affordance, percentile)), 1e-6)
    heat = np.clip(affordance / scale, 0.0, 1.0)

    # Convert normalized affordance to RGB colors
    colors = colormaps[cmap](heat)[:, :3]

    return np.ascontiguousarray(colors, dtype=np.float64)


def material(shader: str, color=(1.0, 1.0, 1.0, 1.0), point_size=None):
    result = rendering.MaterialRecord()
    result.shader = shader
    result.base_color = list(color)
    if point_size is not None:
        result.point_size = int(point_size)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--path", required=True, help="Adapter prediction NPZ")
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--point-size", type=int, default=7)
    parser.add_argument("--color-percentile", type=float, default=95.0)
    args = parser.parse_args()

    if not 0 < args.color_percentile <= 100:
        raise ValueError("--color-percentile must be in (0, 100]")
    
    with np.load(args.path, allow_pickle=False) as data:
        grasps = np.asarray(data["grasps"], dtype=np.float32)
        points = np.asarray(data["points"], dtype=np.float32)
        affordance = np.asarray(data["affordance"], dtype=np.float32).reshape(-1)
        diameter = np.float32(data["diameter"])
    
    if grasps.ndim != 2 or grasps.shape[1] != 17:
        raise ValueError(f"Expected grasps [K,17], got {grasps.shape}")
    if len(grasps) == 0:
        raise RuntimeError("Prediction contains no valid grasps")

    points = metricize_points(points=points, diameter_m=diameter)
    colors = rescale_affordance(affordance=affordance, percentile=args.color_percentile)
    
    cloud = o3d.geometry.PointCloud()
    cloud.points = o3d.utility.Vector3dVector(points.astype(np.float64))
    cloud.colors = o3d.utility.Vector3dVector(colors)

    if not cloud.has_colors() or len(cloud.colors) != len(cloud.points):
        raise RuntimeError("Open3D point cloud did not retain per-point colors")

    top_k_indices = np.argsort(grasps[:, 0])[::-1][: args.top_k]
    top_k_grasps = grasps[top_k_indices]
    grasp_group = GraspGroup(top_k_grasps).to_open3d_geometry_list()

    print(
        f"Prediction path: {args.path}"
        f"points/colors: {len(cloud.points)}/{len(cloud.colors)}"
        f"affordance min/max/mean: {affordance.min():.6f}/{affordance.max():.6f}/{affordance.mean():.6f}"
        f"RGB min: {colors.min(axis=0)}"
        f"RGB max: {colors.max(axis=0)}"
        f"displayed grasps: {len(grasp_group)}"
    )
    
    point_material = material("defaultUnlit", point_size=args.point_size)
    scene = [
        {
            "name": "affordance point cloud",
            "geometry": cloud,
            "material": point_material,
        }
    ]
    for idx, grasp in enumerate(grasp_group):
        color = (1.0, 0.9, 0.05, 1.0) if idx == 0 else (0.1, 1.0, 0.2, 1.0)
        scene.append(
            {
                "name": f"grasp {idx + 1}",
                "geometry": grasp,
                "material": material("defaultUnlit", color=color),
            }
        )

    axes = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.05)
    scene.append(
        {
            "name": "coordinate frame",
            "geometry": axes,
            "material": material("defaultUnlit"),
        }
    )

    o3d.visualization.draw(
        scene,
        title="Affordance-conditioned GraspNet",
        width=1280,
        height=720,
        bg_color=(0.12, 0.12, 0.12, 1.0),
        show_ui=True,
        point_size=args.point_size,
    )

if __name__ == "__main__":
    main()
