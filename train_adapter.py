#!/usr/bin/env python3
"""Train only the LASO affordance adapter around a frozen GraspNet baseline."""

from __future__ import annotations

import argparse
from datetime import datetime
import json
import logging
from tqdm import tqdm
from tqdm.contrib.logging import logging_redirect_tqdm
import random
import sys
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm


from models.adapter import AffordanceGraspNet
from dataset.laso_dataset import LASODataset, split_dataset
from utils.metric import Metric
from utils.geometry_cost import GeometryCost

def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def seed_worker(worker_id):
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)

def move_batch(batch, device):
    return {
        key: value.to(device, non_blocking=True) if torch.is_tensor(value) else value
        for key, value in batch.items()
    }

def compute_obstructed_metrics(logits, costs, valid, temperature):
    """
    Compute obstructed metrics.
    
    Expected_cost = Ei~p[C(i)] = Sum of p(i)C(i), where C(i) is Obstructed cost of candidate i-th, p(i) is probability of candidate i-th

    Selected cost = C(argmax_i(p(i))), it means Obstructed cost of highest probability candidates.

    Returns
    -------
    dict:
        expected_cost: used for gradient
        selected_cost: used for evaluate
    """
    logits = logits.flatten(start_dim=1)
    costs = costs.flatten(start_dim=1)
    valid = valid.flatten(start_dim=1)

    covered = valid.any(dim=1)

    if not covered.any():
        return None

    masked_logits = (
        logits[covered] / temperature
    ).masked_fill(
        ~valid[covered],
        -torch.inf
    )

    probability = masked_logits.softmax(dim=1)

    expected = (
        probability * costs[covered].detach()
    ).sum(dim=1)

    best_index = masked_logits.argmax(
        dim=1,
        keepdim=True
    )

    selected = costs[covered].gather(
        dim=1,
        index=best_index
    ).squeeze(dim=1)

    return {
        "expected_cost": expected.mean(),
        "selected_cost": selected.mean().detach()
    }


def run_epoch(model, loader, config, device, optimizer=None, epoch=1, total_epochs=1):


    training = optimizer is not None
    model.train(training)

    metric = Metric()
    geometry_cost = GeometryCost(**config["geometry"])

    loss_config = config["loss"]
    model_config = config["model"]
    training_config = config["training"]

    mode = "Train" if training else "Validation"
    progress_bar = tqdm(
        loader,
        desc=f"Epoch [{epoch}/{total_epochs}] {mode}",
        leave=False,
        dynamic_ncols=True
    )

    for batch in tqdm(loader, leave=False):

        batch = move_batch(batch, device)

        if training:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(training):

            # Forward pass
            output = model(
                batch["points"],
                batch["affordance"],
                pool_views=int(model_config["pool_views"]),
                eval_views=None,
                max_seeds=int(model_config["max_seeds"])
            )

            # Geometry evaluation
            costs, valid = geometry_cost.compute(
                output,
                batch["points"],
                batch["affordance"]
            )

            # Update feasibility statistics
            valid_count = metric.update_validity(valid)

            # Policy objective
            obstructed_metrics = compute_obstructed_metrics(
                output["logits"],
                costs,
                valid,
                float(loss_config["temperature"])
            )
            
            if obstructed_metrics is None:
                continue

            # Regularization
            view_l2 = output["view_delta"].square().mean()
            rotation_l2 = output["rotation_delta"].square().mean()

            # Total loss
            loss = (
                obstructed_metrics["expected_cost"]
                + float(loss_config["view_delta_l2"]) * view_l2
                + float(loss_config["rotation_delta_l2"]) * rotation_l2
            )

            # Optimization
            if training:
                loss.backward()

                torch.nn.utils.clip_grad_norm_(
                    list(model.adapter_parameters()),
                    float(training_config["gradient_clip_norm"]),
                    error_if_nonfinite=True
                )

                optimizer.step()


            # Update epoch metrics
            metric.update(
                metrics={
                    "expected_cost": obstructed_metrics["expected_cost"],
                    "selected_cost": obstructed_metrics["selected_cost"],
                    "loss": loss,
                    "view_delta_l2": view_l2,
                    "rotation_delta_l2": rotation_l2
                },
                weight=valid_count
            )
            progress_bar.set_postfix(
                loss=f"{loss.item():.4f}",
                expected=f"{obstructed_metrics['expected_cost'].item():.4f}",
                selected=f"{obstructed_metrics['selected_cost'].item():.4f}",
                coverage=f"{metric.covered_examples / metric.examples:.2%}"
            )

    return metric.compute()

def adapter_checkpoint(model, optimizer, scheduler, epoch, config, validation, base_path):
    return {
        'epoch': epoch,
        'adapter_state_dict': model.adapter_state_dict(),
        'adapter_config': {
            'num_view': int(config['model']['num_view']),
            'num_angle': int(config['model']['num_angle']),
            'num_depth': int(config['model']['num_depth']),
            'aff_dim': int(config['model']['aff_dim']),
        },
        'base_graspnet': {
            'checkpoint': str(base_path),
        },
        'optimizer_state_dict': optimizer.state_dict(),
        'scheduler_state_dict': scheduler.state_dict(),
        'config': config,
        'validation': validation,
    }


def main():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/train_adapter.yaml')
    parser.add_argument(
        '--run-name',
        default=None,
        help='Optional TensorBoard/checkpoint run name; must be unique unless resuming',
    )
    args = parser.parse_args()

    config_path = Path(args.config).resolve()
    config = yaml.safe_load(config_path.read_text())
    seed = int(config['training']['seed'])
    seed_everything(seed)
    device = torch.device(config['training']['device'])
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA was requested but is unavailable')

    splits = split_dataset(
        root=config["dataset"]["root"], 
        seed=seed,
        train=0.8,
        val=0.1,
    )
    dataset_options = {
        'diameter_min_m': float(config['dataset']['diameter_min_m']),
        'diameter_max_m': float(config['dataset']['diameter_max_m']),
    }
    train_data = LASODataset(splits['train'], augment=True, **dataset_options)
    val_data = LASODataset(splits['val'], augment=False, **dataset_options)

    generator = torch.Generator().manual_seed(seed)
    loader_options = {
        'batch_size': int(config['training']['batch_size']),
        'num_workers': int(config['training']['workers']),
        'pin_memory': device.type == 'cuda',
        'worker_init_fn': seed_worker,
        'generator': generator,
    }
    train_loader = DataLoader(train_data, shuffle=True, **loader_options)
    val_loader = DataLoader(val_data, shuffle=False, **loader_options)

    # === Initialize GraspNet backbone ===
    base_path = Path(config['model']['base_checkpoint']).resolve()
    if not base_path.is_file():
        raise FileNotFoundError(f'Frozen GraspNet checkpoint not found: {base_path}')
    model = AffordanceGraspNet(
        checkpoint=base_path,
        num_view=int(config['model']['num_view']),
        num_angle=int(config['model']['num_angle']),
        num_depth=int(config['model']['num_depth']),
        aff_dim=int(config['model']['aff_dim']),
    ).to(device)

    # === Initialize optimizer, scheduler ===
    adapter_parameters = list(model.adapter_parameters())
    if not adapter_parameters or any(not parameter.requires_grad for parameter in adapter_parameters):
        raise RuntimeError('Adapter parameter selection is invalid')
    optimizer = torch.optim.AdamW(
        adapter_parameters,
        lr=float(config['training']['learning_rate']),
        weight_decay=float(config['training']['weight_decay']),
    )
    epochs = int(config['training']['epochs'])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=epochs,
        eta_min=float(config['training']['min_learning_rate']),
    )

    # === Prepare save directory ===
    log_root = Path(config['training']['log_root'])
    
    if args.run_name:
        run_name = args.run_name
    else:
        run_name = config['training']['run_name']
    if not run_name:
        run_name = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    resume = config['training']['resume_checkpoint']
    if resume:
        resume = Path(resume).resolve()
        if not resume.is_file():
            raise FileNotFoundError(resume)
        run_dir = resume.parent.parent
    else:
        run_dir = (log_root / run_name).resolve()
        run_dir.mkdir(parents=True, exist_ok=False)
 
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(run_dir / "training.log", mode="a")
        ],
        force=True
    )

    checkpoint_dir = run_dir / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    config['training']['run_name'] = run_dir.name
    if not resume:
        # save config and splits
        (run_dir / 'config.yaml').write_text(yaml.safe_dump(config, sort_keys=False))
        (run_dir / 'split.json').write_text(
            json.dumps(splits, indent=2, default=str) + '\n'
        )
    
    start_epoch = 1
    best = float('inf')
    if resume:
        state = torch.load(resume, map_location=device, weights_only=False)
        model.load_adapter_state_dict(state['adapter_state_dict'])
        optimizer.load_state_dict(state['optimizer_state_dict'])
        scheduler.load_state_dict(state['scheduler_state_dict'])
        start_epoch = int(state['epoch']) + 1
        best = float(state['validation']['loss'])
    logging.info(f"Logs saved at: {run_dir}")
    writer = SummaryWriter(run_dir)
    try:
        with logging_redirect_tqdm():
            for epoch in tqdm(range(start_epoch, epochs + 1), desc=f"Overall progress", dynamic_ncols=True):
                train_metrics = run_epoch(
                    model, train_loader, config, device, optimizer
                )
                validation_metrics = run_epoch(
                    model, val_loader, config, device
                )
                for split_name, metrics in (
                    ('train', train_metrics), ('validation', validation_metrics)
                ):
                    for name, value in metrics.items():
                        writer.add_scalar(f'{split_name}/{name}', value, epoch)
                writer.add_scalar('train/learning_rate', optimizer.param_groups[0]['lr'], epoch)
                logging.info(
                    f"epoch={epoch:03d} train={train_metrics['loss']:.6f} "
                    f"validation={validation_metrics['loss']:.6f} "
                    f"coverage={validation_metrics['coverage']:.3f}"
                )
                scheduler.step()
                state = adapter_checkpoint(
                    model, optimizer, scheduler, epoch, config, validation_metrics, base_path
                )
                torch.save(state, checkpoint_dir / 'last.pt')
                if validation_metrics['loss'] < best:
                    best = validation_metrics['loss']
                    torch.save(state, checkpoint_dir / 'best.pt')

                if epoch % 5 == 0:
                    torch.save(state, checkpoint_dir / f"epoch{epoch}.pt")
    finally:
        writer.close()


if __name__ == '__main__':
    main()
