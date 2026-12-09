import math

import torch
import torch.nn.functional as F
from sklearn.cluster import DBSCAN

from utils.collision_detector2 import GripperCollisionDetector
from utils.human_obstruct_detector import HumanObstructDetector
from utils.loss_utils import batch_viewpoint_params_to_matrix


def masked_mse(pred, target, mask):
    """
    Calculate mean squared error only at positions selected by a mask.

    Parameters
    ----------
    pred:
        Predicted tensor.
    target:
        Target tensor with the same shape as ``pred``.
    mask:
        Boolean mask broadcastable to ``pred``.

    Returns
    -------
    loss:
        Scalar masked mean squared error.
    """
    mask = mask.bool()
    while mask.ndim < pred.ndim:
        mask = mask.unsqueeze(-1)

    mask = mask.expand_as(pred)

    if not mask.any():
        return pred.sum() * 0.0

    return F.mse_loss(
        pred[mask],
        target[mask]
    )

@torch.no_grad()
def compute_affordance_centers(
    xyz,
    aff,
    threshold=0.5,
    eps=0.015,
    min_samples=3
):
    """
    Cluster high-affordance points and calculate an affordance-weighted center
    for each cluster.

    Parameters
    ----------
    xyz:
        Object points shaped ``(N, 3)``.
    aff:
        Point affordance shaped ``(N,)``.
    threshold:
        Minimum affordance used when forming clusters.
    eps:
        DBSCAN neighborhood radius in meters.
    min_samples:
        Minimum DBSCAN cluster size.

    Returns
    -------
    centers:
        Cluster centers shaped ``(M, 3)``.
    """

    mask = aff >= threshold

    if not mask.any():
        return xyz.new_empty((0, 3))

    points = xyz[mask]
    weights = aff[mask]

    labels = DBSCAN(
        eps=eps,
        min_samples=min_samples
    ).fit_predict(
        points.detach().cpu().numpy()
    )

    labels = torch.as_tensor(
        labels,
        device=xyz.device
    )

    centers = []

    for label in labels.unique():

        if label.item() == -1:
            continue

        cluster_mask = labels == label

        cluster_xyz = points[cluster_mask]
        cluster_aff = weights[cluster_mask]

        # Affordance-weighted centroid
        center = (
            cluster_xyz * cluster_aff.unsqueeze(-1)
        ).sum(dim=0) / cluster_aff.sum().clamp_min(1e-8)

        centers.append(center)

    if not centers:
        # Fallback: preserve isolated high-affordance points
        return points

    return torch.stack(centers, dim=0)

@torch.no_grad()
def compute_obstruct_dist_cost(
    endpoints,
    sigma=0.005,
    threshold=0.5,
    cluster_eps=0.015,
    min_samples=3
):
    """
    Calculate a Gaussian obstruction cost from each seed to the closest
    affordance-cluster center. Nearby seeds receive larger costs.

    Parameters
    ----------
    endpoints:
        Adapter outputs containing point clouds, affordance, and seed positions.
    sigma:
        Gaussian distance scale in meters.
    threshold:
        Minimum affordance used to form clusters.
    cluster_eps:
        DBSCAN neighborhood radius in meters.
    min_samples:
        Minimum DBSCAN cluster size.

    Returns
    -------
    dist_cost:
        Per-seed distance costs shaped ``(B, K)``.
    """
    xyz = endpoints["point_clouds"]
    aff = endpoints["affordance"].squeeze(-1)
    seed = endpoints["seed_xyz"]

    B, K, _ = seed.shape

    dist_cost = seed.new_zeros((B, K))

    for b in range(B):

        centers = compute_affordance_centers(
            xyz[b],
            aff[b],
            threshold=threshold,
            eps=cluster_eps,
            min_samples=min_samples
        )

        if centers.shape[0] == 0:
            continue

        distances = torch.cdist(
            seed[b],
            centers
        )
        # (K, M)

        min_dist = distances.amin(dim=-1)
        # (K,)

        dist_cost[b] = torch.exp(
            -min_dist.square() / (2 * sigma**2)
        )

    return dist_cost

def compute_obstruct_dist_loss(
    endpoints,
    sigma=0.005,
    threshold=0.5,
    cluster_eps=0.015,
    min_samples=3
):
    """
    Train seed scores toward one minus the affordance-center distance cost.

    Parameters
    ----------
    endpoints:
        Adapter outputs containing seed scores and distance-cost inputs.
    sigma:
        Gaussian distance scale in meters.
    threshold:
        Minimum affordance used to form clusters.
    cluster_eps:
        DBSCAN neighborhood radius in meters.
    min_samples:
        Minimum DBSCAN cluster size.

    Returns
    -------
    loss:
        Scalar masked seed-score loss.
    """
    seed_score = endpoints["seed_score"]
    mask = endpoints["objectness_mask"]

    dist_cost = compute_obstruct_dist_cost(
        endpoints,
        sigma=sigma,
        threshold=threshold,
        cluster_eps=cluster_eps,
        min_samples=min_samples
    )

    target = 1.0 - dist_cost

    loss = masked_mse(
        seed_score,
        target,
        mask
    )

    return loss

@torch.no_grad()
def compute_obstruct_cost(endpoints):
    """
    Gather the affordance value of every original point selected as a seed.

    Parameters
    ----------
    endpoints:
        Adapter outputs containing affordance and GraspNet seed indices.

    Returns
    -------
    seed_affordance:
        Clamped per-seed affordance costs shaped ``(B, K)``.
    """
    aff = endpoints["affordance"].squeeze(-1)
    seed_inds = endpoints["stage1_outs"]["fp2_inds"].long()
    # (B, K)
    seed_aff = aff.gather(dim=1, index=seed_inds)
    # (B, K)
    return seed_aff.clamp(0.0, 1.0)

def compute_obstruct_loss(endpoints):
    """
    Train seed scores to be low at high-affordance seed points.

    Parameters
    ----------
    endpoints:
        Adapter outputs containing seed scores, objectness, and seed affordance.

    Returns
    -------
    loss:
        Scalar masked seed-score loss.
    """

    seed_score = endpoints["seed_score"]
    mask = endpoints["objectness_mask"]

    aff_cost = compute_obstruct_cost(endpoints)

    target = 1.0 - aff_cost

    loss = masked_mse(
        seed_score,
        target,
        mask
    )

    return loss


@torch.no_grad()
def compute_view_obstruct_cost(
    endpoints,
    max_width=0.10,
    finger_length=0.06,
    finger_thickness=0.01,
    palm_thickness=0.01,
    height=0.02,
    sigma=0.005,
    chunk_size=128,
):
    """
    Calculate human-affordance obstruction for every object candidate whose
    raw width is inside the OpenArm width range. Quality and collision are not
    checked.

    Parameters
    ----------
    endpoints:
        Adapter outputs containing points, affordance, seeds, views, widths,
        and objectness.
    max_width:
        Maximum OpenArm gripper width in meters.
    finger_length, finger_thickness, palm_thickness, height:
        OpenArm gripper proxy dimensions in meters.
    sigma:
        Gaussian obstruction distance scale in meters.
    chunk_size:
        Number of grasp candidates processed together.

    Returns
    -------
    costs:
        Candidate obstruction costs shaped ``(B, K, V, A, D)``.
    valid:
        Object-and-width validity mask with the same shape.
    """
    xyz = endpoints["point_clouds"]
    aff = endpoints["affordance"]
    seed = endpoints["seed_xyz"]
    objectness = endpoints["objectness_mask"].bool()
    view_xyz = endpoints["view_xyz"].to(device=seed.device, dtype=seed.dtype)
    width_pred = endpoints["stage2_outs"]["grasp_width_pred"]

    if aff.ndim == 3:
        aff = aff.squeeze(-1)
    
    B, K, V, A, D = width_pred.shape
    
    # GraspNet decoding scales the width head by 1.2 before clamping. Keep it
    # unclamped so negative and over-wide predictions remain invalid.
    raw_width = 1.2 * width_pred
    valid = (
        objectness[:, :, None, None, None]
        & (raw_width > 0)
        & (raw_width <= max_width)
    )
    costs = raw_width.new_zeros(raw_width.shape)

    angle = torch.arange(A, device=seed.device, dtype=seed.dtype) * math.pi / A
    directions = -view_xyz[:, None, :].expand(V, A, 3).reshape(-1, 3)
    angles = angle[None, :].expand(V, A).reshape(-1)
    rotations = batch_viewpoint_params_to_matrix(directions, angles).reshape(V, A, 3, 3)
    depths = (torch.arange(D, device=seed.device, dtype=seed.dtype) + 1) * 0.01

    detector = HumanObstructDetector(
        finger_length=finger_length,
        finger_thickness=finger_thickness,
        palm_thickness=palm_thickness,
        height=height,
        sigma=sigma,
    )

    flat_size = K * V * A * D
    for batch_idx in range(B):
        flat_valid = valid[batch_idx].reshape(flat_size)
        valid_indices = flat_valid.nonzero(as_tuple=True)[0]

        for candidate_indices in valid_indices.split(chunk_size):
            remainder = candidate_indices
            depth_idx = remainder % D
            remainder = remainder // D
            angle_idx = remainder % A
            remainder = remainder // A
            view_idx = remainder % V
            seed_idx = remainder // V

            candidate_rotations = rotations[view_idx, angle_idx]
            candidate_translations = seed[batch_idx, seed_idx]
            candidate_widths = raw_width[batch_idx].reshape(-1)[candidate_indices]
            candidate_depths = depths[depth_idx]

            gripper_points = (
                xyz[batch_idx].unsqueeze(0)
                - candidate_translations.unsqueeze(1)
            ) @ candidate_rotations

            candidate_costs = detector.detect(
                gripper_points=gripper_points,
                aff=aff[batch_idx],
                grasp_widths=candidate_widths,
                grasp_depths=candidate_depths,
            )
            costs[batch_idx].reshape(-1)[candidate_indices] = candidate_costs

    return costs, valid


def compute_view_obstruct_loss(
    endpoints,
    temperature=0.25,
    max_width=0.10,
    finger_length=0.06,
    finger_thickness=0.01,
    palm_thickness=0.01,
    height=0.02,
    sigma=0.005,
    chunk_size=128,
):
    """
    Minimize expected human-affordance obstruction under the adapted view
    policy. Each view uses its least-obstructing valid angle/depth candidate.

    Parameters
    ----------
    endpoints:
        Adapter outputs containing adapted view scores and obstruction inputs.
    temperature:
        Softmax temperature for adapted view scores.
    max_width:
        Maximum OpenArm gripper width in meters.
    finger_length, finger_thickness, palm_thickness, height:
        OpenArm gripper proxy dimensions in meters.
    sigma:
        Gaussian obstruction distance scale in meters.
    chunk_size:
        Number of grasp candidates processed together.

    Returns
    -------
    loss:
        Scalar expected view-obstruction loss.
    """
    costs, valid = compute_view_obstruct_cost(
        endpoints,
        max_width=max_width,
        finger_length=finger_length,
        finger_thickness=finger_thickness,
        palm_thickness=palm_thickness,
        height=height,
        sigma=sigma,
        chunk_size=chunk_size,
    )

    view_valid = valid.any(dim=(-2, -1))
    view_cost = costs.masked_fill(~valid, torch.inf).amin(dim=(-2, -1))
    view_cost = torch.where(view_valid, view_cost, torch.zeros_like(view_cost))

    logits = endpoints["adapt_view_score"]
    covered = view_valid.any(dim=-1)
    if not covered.any():
        return logits.sum() * 0.0

    masked_logits = (logits[covered] / temperature).masked_fill(
        ~view_valid[covered],
        -torch.inf,
    )
    probability = masked_logits.softmax(dim=-1)
    expected_cost = (probability * view_cost[covered].detach()).sum(dim=-1)
    return expected_cost.mean()


@torch.no_grad()
def compute_collision_cost(
    endpoints,
    max_width=0.10,
    finger_length=0.06,
    finger_thickness=0.01,
    palm_thickness=0.01,
    height=0.02,
    approach_dist=0.03,
    collision_thresh=0.05,
    empty_thresh=0.01,
    chunk_size=128,
):
    """
    Calculate binary collision and empty-grasp costs for object candidates
    whose raw widths are inside the OpenArm width range. Quality is not checked.

    Parameters
    ----------
    endpoints:
        Adapter outputs containing points, seeds, views, widths, and objectness.
    max_width:
        Maximum OpenArm gripper width in meters.
    finger_length, finger_thickness, palm_thickness, height:
        OpenArm gripper proxy dimensions in meters.
    approach_dist:
        Collision-checking distance behind the gripper palm in meters.
    collision_thresh:
        Maximum accepted collision ratio.
    empty_thresh:
        Minimum accepted inner-gripper point ratio.
    chunk_size:
        Number of grasp candidates processed together.

    Returns
    -------
    costs:
        Binary candidate costs shaped ``(B, K, V, A, D)``.
    candidate_valid:
        Object-and-width validity mask with the same shape.
    """
    xyz = endpoints["point_clouds"]
    seed = endpoints["seed_xyz"]
    objectness = endpoints["objectness_mask"].bool()
    view_xyz = endpoints["view_xyz"].to(device=seed.device, dtype=seed.dtype)
    width_pred = endpoints["stage2_outs"]["grasp_width_pred"]

    B, K, V, A, D = width_pred.shape
    raw_width = 1.2 * width_pred
    candidate_valid = (
        objectness[:, :, None, None, None]
        & (raw_width > 0)
        & (raw_width <= max_width)
    )
    costs = raw_width.new_zeros(raw_width.shape)

    angle = torch.arange(A, device=seed.device, dtype=seed.dtype) * math.pi / A
    directions = -view_xyz[:, None, :].expand(V, A, 3).reshape(-1, 3)
    angles = angle[None, :].expand(V, A).reshape(-1)
    rotations = batch_viewpoint_params_to_matrix(directions, angles).reshape(V, A, 3, 3)
    depths = (torch.arange(D, device=seed.device, dtype=seed.dtype) + 1) * 0.01

    detector = GripperCollisionDetector(
        finger_length=finger_length,
        finger_thickness=finger_thickness,
        palm_thickness=palm_thickness,
        height=height,
        approach_dist=approach_dist,
        collision_thresh=collision_thresh,
        empty_thresh=empty_thresh,
    )

    flat_size = K * V * A * D
    for batch_idx in range(B):
        valid_indices = candidate_valid[batch_idx].reshape(flat_size).nonzero(as_tuple=True)[0]

        for candidate_indices in valid_indices.split(chunk_size):
            remainder = candidate_indices
            depth_idx = remainder % D
            remainder = remainder // D
            angle_idx = remainder % A
            remainder = remainder // A
            view_idx = remainder % V
            seed_idx = remainder // V

            candidate_rotations = rotations[view_idx, angle_idx]
            candidate_translations = seed[batch_idx, seed_idx]
            candidate_widths = raw_width[batch_idx].reshape(-1)[candidate_indices]
            candidate_depths = depths[depth_idx]

            gripper_points = (
                xyz[batch_idx].unsqueeze(0)
                - candidate_translations.unsqueeze(1)
            ) @ candidate_rotations

            feasible = detector.detect(
                gripper_points=gripper_points,
                grasp_widths=candidate_widths,
                grasp_depths=candidate_depths,
            )
            costs[batch_idx].reshape(-1)[candidate_indices] = (~feasible).to(costs.dtype)

    return costs, candidate_valid


def compute_collision_loss(
    endpoints,
    temperature=0.25,
    max_width=0.10,
    finger_length=0.06,
    finger_thickness=0.01,
    palm_thickness=0.01,
    height=0.02,
    approach_dist=0.03,
    collision_thresh=0.05,
    empty_thresh=0.01,
    chunk_size=128,
):
    """
    Minimize the expected collision and empty-grasp failure rate under the
    adapted view policy.

    Parameters
    ----------
    endpoints:
        Adapter outputs containing adapted view scores and collision inputs.
    temperature:
        Softmax temperature for adapted view scores.
    max_width:
        Maximum OpenArm gripper width in meters.
    finger_length, finger_thickness, palm_thickness, height:
        OpenArm gripper proxy dimensions in meters.
    approach_dist:
        Collision-checking distance behind the gripper palm in meters.
    collision_thresh:
        Maximum accepted collision ratio.
    empty_thresh:
        Minimum accepted inner-gripper point ratio.
    chunk_size:
        Number of grasp candidates processed together.

    Returns
    -------
    loss:
        Scalar expected collision loss.
    """
    costs, candidate_valid = compute_collision_cost(
        endpoints,
        max_width=max_width,
        finger_length=finger_length,
        finger_thickness=finger_thickness,
        palm_thickness=palm_thickness,
        height=height,
        approach_dist=approach_dist,
        collision_thresh=collision_thresh,
        empty_thresh=empty_thresh,
        chunk_size=chunk_size,
    )

    view_valid = candidate_valid.any(dim=(-2, -1))
    valid_count = candidate_valid.sum(dim=(-2, -1)).clamp_min(1)
    view_cost = (costs * candidate_valid).sum(dim=(-2, -1)) / valid_count

    logits = endpoints["adapt_view_score"]
    covered = view_valid.any(dim=-1)
    if not covered.any():
        return logits.sum() * 0.0

    masked_logits = (logits[covered] / temperature).masked_fill(
        ~view_valid[covered],
        -torch.inf,
    )
    probability = masked_logits.softmax(dim=-1)
    expected_cost = (probability * view_cost[covered].detach()).sum(dim=-1)
    return expected_cost.mean()
