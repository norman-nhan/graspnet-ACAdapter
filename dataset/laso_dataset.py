"""LASO full-shape data for affordance-adapter training.

LASO points are normalized shapes, while the frozen GraspNet crop operators
use metres.  This loader explicitly maps each shape to a configurable metric
diameter.  The conversion is an augmentation assumption, not recovered object
scale or physical grasp supervision.
"""

from __future__ import annotations
import logging 
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

@dataclass(frozen=True)
class LASOSample:
    path: Path
    shape_id: str
    affordance_type: str
    object_class: str


def discover_laso_samples(root, affordance_types=None, point_count=2048):
    """Read lightweight metadata and return a stable sample list."""
    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError(f'LASO adapter data root does not exist: {root}')
    allowed = set(affordance_types or ())
    samples = []
    for path in sorted(root.glob('*/*.npz')):
        with np.load(path, allow_pickle=False) as archive:
            missing = {'points', 'affordance', 'shape_id', 'affordance_type'} - set(archive.files)
            if missing:
                raise ValueError(f'{path} is missing fields: {sorted(missing)}')
            points = archive['points']
            if points.shape != (point_count, 3):
                raise ValueError(
                    f'{path} has points {points.shape}; expected exactly ({point_count}, 3)'
                )
            if archive['affordance'].reshape(-1).shape != (point_count,):
                raise ValueError(f'{path} has an affordance mask with the wrong length')
            affordance_type = str(archive['affordance_type'].item())
            if allowed and affordance_type not in allowed:
                continue
            samples.append(
                LASOSample(
                    path=path,
                    shape_id=str(archive['shape_id'].item()),
                    affordance_type=affordance_type,
                    object_class=(
                        str(archive['object_class'].item())
                        if 'object_class' in archive.files else path.stem
                    ),
                )
            )
    if not samples:
        raise ValueError(f'No matching LASO samples found under {root}')
    return samples


def object_disjoint_split(samples, seed=42, validation_fraction=0.1, test_fraction=0.1):
    """Split by shape id so grasp/wrap labels for one shape stay together."""
    if validation_fraction < 0 or test_fraction < 0 or validation_fraction + test_fraction >= 1:
        raise ValueError('validation_fraction and test_fraction must be non-negative and sum below 1')
    shape_ids = sorted({sample.shape_id for sample in samples})
    if len(shape_ids) < 3:
        raise ValueError('Need at least three shapes for train/validation/test splits')
    random.Random(seed).shuffle(shape_ids)
    validation_count = max(1, round(len(shape_ids) * validation_fraction))
    test_count = max(1, round(len(shape_ids) * test_fraction))
    train_count = len(shape_ids) - validation_count - test_count
    if train_count < 1:
        raise ValueError('Split leaves no training shapes')
    groups = {
        'train': set(shape_ids[:train_count]),
        'validation': set(shape_ids[train_count:train_count + validation_count]),
        'test': set(shape_ids[train_count + validation_count:]),
    }
    return {
        name: [sample for sample in samples if sample.shape_id in ids]
        for name, ids in groups.items()
    }


def split_dataset(
    root: str,
    train: float = 0.8,
    val: float =0.1,
    seed: int = 1234687
):
    """Split dataset into train, val and test sets.
    Args:
        root: path to dataset root directory.
        train: fraction of dataset use for training
        val: fraction of dataset use for validation
    Returns:
        dict: contains npz paths for each split
    """
   
    if train + val > 1.0:
        raise ValueError("Sum of train and val must be less than 1.0")
    
    root = Path(root).resolve()
    paths = list(root.rglob("*.npz"))
    random.Random(seed).shuffle(paths)
    train = train * len(paths)
    val = val * len(paths)
    train_paths = paths[:int(train)]
    val_paths = paths[int(train):int(train+val)]
    test_paths = paths[int(train+val):]
    logging.info(
        f"train: {len(train_paths)} "
        f"val: {len(val_paths)} "
        f"test: {len(test_paths)} "
    )
    return {
        "train": train_paths,
        "val": val_paths,
        "test": test_paths,
    }

def load_npz(file: str):
    with np.load(file, allow_pickle=False) as archive:
        points = np.asarray(archive['points'], dtype=np.float32)
        affordance = np.asarray(archive['affordance'], dtype=np.float32).reshape(-1)
    if points.ndim != 2 or points.shape[1] != 3 or affordance.shape != (len(points),):
        raise ValueError('Expected points [N,3] and affordance [N]')
    return (points, affordance)

def metricize_points(points, diameter_m, rotation_radians=0.0):
    """This function do the following: 
    1. Center point cloud
    2. Scale point cloud to fit inside a sphere with raidus=diameter_m/2
    3. Rotate point cloud by rotation_radians around z-axis
    4. Return the transformed point cloud

    The reason is because normalized point cloud has no metrics 
    so it cannot be evaluated by graspnet which use real metric to predict grasp width, collision, etc.

    Args:
        points (np.ndarray): Point cloud of shape (N, 3)
        diameter_m (float): The target diameter in meters
        rotation_radians (float): The rotation angle in radians
    Returns:
        np.ndarray: Transformed point cloud of shape (N, 3)
    """
    points = np.asarray(points, dtype=np.float32)
    centered = points - points.mean(axis=0, keepdims=True)
    radius = np.linalg.norm(centered, axis=1).max()
    if not np.isfinite(radius) or radius <= 1e-8:
        raise ValueError('Point cloud has zero or invalid radius')
    centered *= np.float32(0.5 * diameter_m / radius)
    cosine, sine = np.cos(rotation_radians), np.sin(rotation_radians)
    rotation = np.asarray(
        [[cosine, -sine, 0.0], [sine, cosine, 0.0], [0.0, 0.0, 1.0]],
        dtype=np.float32,
    )
    return centered @ rotation.T

class LASODataset(Dataset):
    def __init__(
        self,
        paths,
        diameter_min_m=0.08,
        diameter_max_m=0.20,
        augment=False,
    ):
        self.check_data(paths)
        self.paths = list(paths)
        self.diameter_min_m = float(diameter_min_m)
        self.diameter_max_m = float(diameter_max_m)
        if not 0 < self.diameter_min_m <= self.diameter_max_m:
            raise ValueError('Expected 0 < diameter_min_m <= diameter_max_m')
        self.augment = bool(augment)

    @staticmethod
    def check_data(paths):
        for p in paths:
            data = np.load(p)
            if data["points"] is None:
                raise ValueError("points is None")
            if data["affordance"] is None:
                raise ValueError("affordance is None")
        logging.info("Data check passed successfully!")



    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        path = self.paths[index]
        # load npz to get points and affordance
        points, affordance = load_npz(path)
        # === transform cloud ===
        if self.augment: # scale and rotate cloud
            diameter = np.random.uniform(self.diameter_min_m, self.diameter_max_m)
            angle = np.random.uniform(-np.pi, np.pi)
        else: # only scale
            diameter = 0.5 * (self.diameter_min_m + self.diameter_max_m)
            angle = 0.0
        points = metricize_points(points, diameter, angle)
        # === end transform
        return {
            'points': torch.from_numpy(points.copy()),
            'affordance': torch.from_numpy(affordance.copy()).clamp(0.0, 1.0), # keep affordance in range [0, 1]
        }
