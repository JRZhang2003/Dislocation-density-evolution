"""Standalone evaluation script for physics-discovery model."""

from __future__ import annotations

import argparse
import json
import os

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from data.dataset import build_splits, load_npz
from models.physics_velocity_model import PhysicsDiscoveryModel
from utils.metrics import mse_np, r2_np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate trained model.")
    parser.add_argument("--dataset-path", type=str, required=True, help="Dataset .npz path.")
    parser.add_argument("--checkpoint", type=str, required=True, help="Checkpoint .pt path.")
    parser.add_argument("--batch-size", type=int, default=8192, help="Evaluation batch size.")
    parser.add_argument("--num-workers", type=int, default=16, help="DataLoader workers.")
    parser.add_argument("--device", type=str, default="cuda", help="cuda or cpu.")
    return parser.parse_args()


def load_checkpoint(path: str):
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Checkpoint not found: {path}\n"
            "Please run training first, or pass an existing checkpoint path via --checkpoint."
        )
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def main() -> None:
    args = parse_args()
    ckpt = load_checkpoint(args.checkpoint)
    cfg = ckpt["config"]

    data = load_npz(args.dataset_path)
    _, _, test_set, _ = build_splits(
        data=data,
        val_ratio=float(cfg["dataset"]["val_ratio"]),
        test_ratio=float(cfg["dataset"]["test_ratio"]),
        seed=int(cfg["seed"]),
        normalize_keys=list(cfg["dataset"]["normalize_keys"]),
    )
    loader_kwargs = {
        "dataset": test_set,
        "batch_size": args.batch_size,
        "shuffle": False,
        "num_workers": args.num_workers,
        "pin_memory": True,
    }
    if args.num_workers > 0:
        loader_kwargs["prefetch_factor"] = 4
        loader_kwargs["persistent_workers"] = True
    test_loader = DataLoader(**loader_kwargs)

    box_lx = float(data.get("meta_box_lx", np.array([256.0], dtype=np.float32))[0])
    box_ly = float(data.get("meta_box_ly", np.array([256.0], dtype=np.float32))[0])
    core_eps = float(data.get("meta_core_eps", np.array([1e-3], dtype=np.float32))[0])

    device = torch.device("cuda" if args.device == "cuda" and torch.cuda.is_available() else "cpu")
    model = PhysicsDiscoveryModel(
        box_lx=box_lx,
        box_ly=box_ly,
        core_eps=core_eps,
        fourier_order=int(cfg["model"]["fourier_order"]),
        hidden_dim=int(cfg["model"]["hidden_dim"]),
        depth=int(cfg["model"]["depth"]),
        dropout=float(cfg["model"]["dropout"]),
    )
    # Model class handles backward-compatible loading for legacy checkpoints.
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)
    model.eval()
    loss_fn = nn.MSELoss()

    all_true = []
    all_pred = []
    all_losses = []
    with torch.no_grad():
        for xb, yb in test_loader:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            pred = model(xb)
            loss = loss_fn(pred, yb)
            all_losses.append(float(loss.item()))
            all_true.append(yb.detach().cpu().numpy())
            all_pred.append(pred.detach().cpu().numpy())

    y_true = np.concatenate(all_true, axis=0).reshape(-1)
    y_pred = np.concatenate(all_pred, axis=0).reshape(-1)
    mse = mse_np(y_true, y_pred)
    r2 = r2_np(y_true, y_pred)

    print(json.dumps({"test_mse": mse, "test_r2": r2}, indent=2))


if __name__ == "__main__":
    main()
