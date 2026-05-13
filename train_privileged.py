"""Train the privileged-skip DDD velocity model.

This entry point expects raw DDD states in an npz file:
    positions: (n_samples, n_dislocations, 2)
    signs: (n_samples, n_dislocations)
    target_index: optional scalar/vector, default target is index 0
    tau_ext: (n_samples,)
    v: (n_samples,)

It also accepts the repository's two-dislocation schema
``x1/y1/x2/y2/s1/s2/tau_ext/v`` and precomputed
``inner_features/s_target/tau_ext/v`` arrays.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from typing import Dict, Tuple

import matplotlib
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, WeightedRandomSampler

matplotlib.use("Agg", force=True)
import matplotlib.pyplot as plt

from data.dataset import split_indices
from data.environment_features import (
    DislocationEnvironmentDataset,
    EnvironmentFeatureConfig,
    InnerFeatureStandardization,
    apply_inner_feature_standardization,
    build_environment_feature_table,
    fit_inner_feature_standardization,
    load_environment_npz,
)
from models.privileged_velocity_model import FeatureImportance, PrivilegedDislocationVelocityModel
from utils.logger import create_logger
from utils.metrics import r2_np
from utils.repro import set_seed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train privileged-skip DDD velocity model.")
    parser.add_argument("--config", type=str, default="configs/privileged_config.json", help="Config JSON path.")
    parser.add_argument("--dataset-path", type=str, default=None, help="Override dataset path.")
    parser.add_argument("--output-dir", type=str, default="artifacts/runs/privileged", help="Output run dir.")
    parser.add_argument("--resume-from", type=str, default=None, help="Optional checkpoint path.")
    return parser.parse_args()


class RobustRegressionLoss(nn.Module):
    def __init__(self, name: str = "huber", huber_delta: float = 0.75) -> None:
        super().__init__()
        self.name = str(name).lower()
        if self.name == "mse":
            self.loss = nn.MSELoss()
        elif self.name == "huber":
            self.loss = nn.HuberLoss(delta=float(huber_delta))
        elif self.name == "smooth_l1":
            self.loss = nn.SmoothL1Loss(beta=float(huber_delta))
        else:
            raise ValueError("loss.name must be mse|huber|smooth_l1.")

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return self.loss(pred, target)


def make_loader(
    dataset: DislocationEnvironmentDataset,
    batch_size: int,
    shuffle: bool,
    num_workers: int,
    sampler: WeightedRandomSampler | None = None,
) -> DataLoader:
    num_workers = int(max(32, min(64, num_workers)))
    kwargs = {
        "dataset": dataset,
        "batch_size": int(batch_size),
        "num_workers": num_workers,
        "pin_memory": True,
        "persistent_workers": True,
        "prefetch_factor": 4,
    }
    if sampler is None:
        kwargs["shuffle"] = bool(shuffle)
    else:
        kwargs["sampler"] = sampler
        kwargs["shuffle"] = False
    return DataLoader(**kwargs)


def build_tau_ext_sampler(
    tau_ext: np.ndarray,
    num_samples: int,
    num_bins: int,
    power: float,
    use_abs: bool,
) -> WeightedRandomSampler | None:
    values = np.abs(tau_ext) if use_abs else tau_ext
    vmin = float(np.min(values))
    vmax = float(np.max(values))
    if not np.isfinite(vmin) or not np.isfinite(vmax) or abs(vmax - vmin) < 1.0e-12:
        return None

    num_bins = int(max(2, num_bins))
    edges = np.linspace(vmin, vmax, num_bins + 1, dtype=np.float64)
    bin_id = np.digitize(values, edges[1:-1], right=False)
    counts = np.bincount(bin_id, minlength=num_bins).astype(np.float64)
    counts[counts < 1.0] = 1.0
    weights = np.power(1.0 / counts[bin_id], float(max(0.0, power)))
    return WeightedRandomSampler(
        weights=torch.as_tensor(weights, dtype=torch.double),
        num_samples=int(num_samples),
        replacement=True,
    )


def build_splits_from_features(
    table: Dict[str, object],
    val_ratio: float,
    test_ratio: float,
    seed: int,
    normalize_inner: bool = True,
    normalize_primitive_neighbors: bool = False,
) -> Tuple[
    DislocationEnvironmentDataset,
    DislocationEnvironmentDataset,
    DislocationEnvironmentDataset,
    InnerFeatureStandardization,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    inner = np.asarray(table["inner_features"], dtype=np.float32)
    s_target = np.asarray(table["s_target"], dtype=np.float32)
    tau_ext = np.asarray(table["tau_ext"], dtype=np.float32)
    target = np.asarray(table["target"], dtype=np.float32)
    feature_names = [str(x) for x in table["feature_names"]]

    train_idx, val_idx, test_idx = split_indices(
        n=target.shape[0],
        val_ratio=float(val_ratio),
        test_ratio=float(test_ratio),
        seed=int(seed),
    )
    if normalize_inner:
        stats = fit_inner_feature_standardization(inner, train_idx=train_idx, feature_names=feature_names)
        if not normalize_primitive_neighbors:
            for i, name in enumerate(feature_names):
                if name.startswith("nn") and any(name.endswith(suffix) for suffix in ("_s", "_dx", "_dy", "_r2")):
                    stats.mean[i] = 0.0
                    stats.std[i] = 1.0
        inner_z = apply_inner_feature_standardization(inner, stats=stats)
    else:
        stats = InnerFeatureStandardization(
            mean=np.zeros(inner.shape[1], dtype=np.float32),
            std=np.ones(inner.shape[1], dtype=np.float32),
            feature_names=feature_names,
        )
        inner_z = inner.astype(np.float32)

    return (
        DislocationEnvironmentDataset(inner_z[train_idx], s_target[train_idx], tau_ext[train_idx], target[train_idx]),
        DislocationEnvironmentDataset(inner_z[val_idx], s_target[val_idx], tau_ext[val_idx], target[val_idx]),
        DislocationEnvironmentDataset(inner_z[test_idx], s_target[test_idx], tau_ext[test_idx], target[test_idx]),
        stats,
        train_idx,
        val_idx,
        test_idx,
    )


def evaluate_model(
    model: PrivilegedDislocationVelocityModel,
    loader: DataLoader,
    device: torch.device,
    loss_fn: nn.Module,
    use_amp: bool,
) -> Tuple[float, float]:
    model.eval()
    losses = []
    y_true = []
    y_pred = []
    with torch.no_grad():
        for xb, yb in loader:
            inner = xb["inner_features"].to(device, non_blocking=True)
            s_target = xb["s_target"].to(device, non_blocking=True)
            tau_ext = xb["tau_ext"].to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            with torch.cuda.amp.autocast(enabled=use_amp):
                pred = model(inner, s_target=s_target, tau_ext=tau_ext)
                loss = loss_fn(pred, yb)
            losses.append(float(loss.item()))
            y_true.append(yb.detach().cpu().numpy())
            y_pred.append(pred.detach().cpu().numpy())

    y_true_np = np.concatenate(y_true, axis=0).reshape(-1)
    y_pred_np = np.concatenate(y_pred, axis=0).reshape(-1)
    return float(np.mean(losses)), float(r2_np(y_true_np, y_pred_np))


def save_feature_importance_csv(importance: FeatureImportance, path: str) -> None:
    order = np.argsort(importance.scores)[::-1]
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["feature", "importance"])
        for idx in order:
            writer.writerow([importance.names[int(idx)], float(importance.scores[int(idx)])])


def plot_feature_importance(
    importance: FeatureImportance,
    path: str,
    top_k: int = 32,
    title: str = "Internal Stress Detector Feature Importance",
) -> None:
    top = importance.topk(top_k)
    names = top.names[::-1]
    scores = top.scores[::-1]

    height = max(5.0, 0.28 * len(names) + 1.5)
    plt.figure(figsize=(9.5, height))
    y = np.arange(len(names))
    plt.barh(y, scores, color="#2f6f73")
    plt.yticks(y, names, fontsize=8)
    plt.xlabel("Mean absolute first-layer weight")
    plt.title(title)
    plt.grid(axis="x", alpha=0.25)
    plt.tight_layout()
    plt.savefig(path, dpi=260)
    plt.close()


def main() -> None:
    args = parse_args()
    with open(args.config, "r", encoding="utf-8-sig") as f:
        cfg = json.load(f)
    if args.dataset_path is not None:
        cfg["dataset"]["path"] = args.dataset_path

    set_seed(int(cfg.get("seed", 42)))
    os.makedirs(args.output_dir, exist_ok=True)
    logger = create_logger(args.output_dir)

    device_name = str(cfg.get("device", "cuda"))
    if device_name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("This optimized training path expects a CUDA GPU, but torch.cuda.is_available() is false.")
    device = torch.device(device_name)

    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")

    data = load_environment_npz(cfg["dataset"]["path"])
    env_cfg = EnvironmentFeatureConfig.from_dict(cfg.get("features", {}))
    table = build_environment_feature_table(data=data, config=env_cfg, target_key=str(cfg["dataset"].get("target_key", "v")))
    feature_names = [str(x) for x in table["feature_names"]]

    train_set, val_set, test_set, stats, train_idx, _, _ = build_splits_from_features(
        table=table,
        val_ratio=float(cfg["dataset"]["val_ratio"]),
        test_ratio=float(cfg["dataset"]["test_ratio"]),
        seed=int(cfg.get("seed", 42)),
        normalize_inner=bool(cfg["dataset"].get("normalize_inner_features", True)),
        normalize_primitive_neighbors=bool(cfg["dataset"].get("normalize_primitive_neighbors", False)),
    )

    with open(os.path.join(args.output_dir, "inner_feature_stats.json"), "w", encoding="utf-8") as f:
        json.dump(stats.to_dict(), f, indent=2)
    with open(os.path.join(args.output_dir, "environment_feature_config.json"), "w", encoding="utf-8") as f:
        json.dump(env_cfg.to_dict(), f, indent=2)

    train_cfg = cfg["train"]
    sampler = None
    strat_cfg = train_cfg.get("stratified_sampling", {})
    if isinstance(strat_cfg, dict) and bool(strat_cfg.get("enabled", True)):
        tau_ext = np.asarray(table["tau_ext"], dtype=np.float32)
        sampler = build_tau_ext_sampler(
            tau_ext=tau_ext[train_idx],
            num_samples=len(train_set),
            num_bins=int(strat_cfg.get("num_bins", 32)),
            power=float(strat_cfg.get("power", 1.0)),
            use_abs=bool(strat_cfg.get("use_abs", False)),
        )

    train_loader = make_loader(
        train_set,
        batch_size=int(cfg["dataset"]["batch_size"]),
        shuffle=sampler is None,
        num_workers=int(cfg["dataset"].get("num_workers", 64)),
        sampler=sampler,
    )
    val_loader = make_loader(
        val_set,
        batch_size=int(cfg["dataset"]["batch_size"]),
        shuffle=False,
        num_workers=int(cfg["dataset"].get("num_workers", 64)),
    )
    test_loader = make_loader(
        test_set,
        batch_size=int(cfg["dataset"]["batch_size"]),
        shuffle=False,
        num_workers=int(cfg["dataset"].get("num_workers", 64)),
    )

    model_cfg = cfg["model"]
    model = PrivilegedDislocationVelocityModel(
        inner_dim=len(feature_names),
        hidden_dim=int(model_cfg.get("hidden_dim", 256)),
        depth=int(model_cfg.get("depth", 3)),
        dropout=float(model_cfg.get("dropout", 0.05)),
        activation=str(model_cfg.get("activation", "silu")),
        init_w_ext=float(model_cfg.get("init_w_ext", 1.0)),
        init_w_inner=float(model_cfg.get("init_w_inner", 1.0)),
        use_feature_gates=bool(model_cfg.get("use_feature_gates", True)),
        gate_init=float(model_cfg.get("gate_init", 0.95)),
        feature_names=feature_names,
        detector_type=str(model_cfg.get("detector_type", "mlp")),
        token_hidden_dim=int(model_cfg.get("token_hidden_dim", 128)),
        token_depth=int(model_cfg.get("token_depth", 3)),
        token_out_dim=int(model_cfg.get("token_out_dim", 32)),
        use_log_r2=bool(model_cfg.get("use_log_r2", True)),
        use_geometric_token_features=bool(model_cfg.get("use_geometric_token_features", True)),
        angular_order=int(model_cfg.get("angular_order", 4)),
        radial_rbf_dim=int(model_cfg.get("radial_rbf_dim", 12)),
        radial_log_min=float(model_cfg.get("radial_log_min", -12.5)),
        radial_log_max=float(model_cfg.get("radial_log_max", -0.7)),
        token_eps=float(model_cfg.get("token_eps", 1.0e-12)),
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(train_cfg["lr"]),
        weight_decay=float(train_cfg.get("weight_decay", 1.0e-5)),
    )
    loss_cfg = train_cfg.get("loss", {})
    loss_fn = RobustRegressionLoss(
        name=str(loss_cfg.get("name", "huber")),
        huber_delta=float(loss_cfg.get("huber_delta", 0.75)),
    )
    use_amp = bool(train_cfg.get("amp", True)) and device.type == "cuda"
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)
    w_l1 = float(train_cfg.get("w_l1_sparse", 1.0e-6))
    w_gate_l1 = float(train_cfg.get("w_gate_sparse", 1.0e-4))
    grad_clip = float(train_cfg.get("grad_clip_norm", 10.0))
    best_val_loss = float("inf")
    start_epoch = 1

    if args.resume_from is not None:
        if not os.path.exists(args.resume_from):
            raise FileNotFoundError(f"Resume checkpoint not found: {args.resume_from}")
        try:
            ckpt = torch.load(args.resume_from, map_location="cpu", weights_only=False)
        except TypeError:
            ckpt = torch.load(args.resume_from, map_location="cpu")
        model.load_state_dict(ckpt["model_state_dict"])
        if "optimizer_state_dict" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        start_epoch = int(ckpt.get("epoch", 0)) + 1
        best_val_loss = float(ckpt.get("best_val_loss", best_val_loss))

    logger.info("Start privileged-skip training")
    logger.info(f"Device: {device}")
    logger.info(f"Samples train/val/test: {len(train_set)}/{len(val_set)}/{len(test_set)}")
    logger.info(f"Internal feature dim: {len(feature_names)}")
    logger.info(f"Environment features: {env_cfg.to_dict()}")
    logger.info(f"Detector type: {str(model_cfg.get('detector_type', 'mlp'))}")
    logger.info(f"DataLoader workers: {int(max(32, min(64, int(cfg['dataset'].get('num_workers', 64)))))}")
    logger.info(f"AMP enabled via torch.cuda.amp.autocast/GradScaler: {use_amp}")

    best_ckpt = os.path.join(args.output_dir, "best_model.pt")
    last_ckpt = os.path.join(args.output_dir, "last_model.pt")
    epochs = int(train_cfg["epochs"])
    log_every = int(train_cfg.get("log_every", 20))

    for epoch in range(start_epoch, epochs + 1):
        model.train()
        batch_losses = []
        for step, (xb, yb) in enumerate(train_loader, start=1):
            inner = xb["inner_features"].to(device, non_blocking=True)
            s_target = xb["s_target"].to(device, non_blocking=True)
            tau_ext = xb["tau_ext"].to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=use_amp):
                out = model.forward_with_latents(inner, s_target=s_target, tau_ext=tau_ext)
                data_loss = loss_fn(out["v"], yb)
                l1_loss = model.l1_detector_penalty()
                gate_loss = model.l1_gate_penalty()
                loss = data_loss + w_l1 * l1_loss + w_gate_l1 * gate_loss

            scaler.scale(loss).backward()
            if grad_clip > 0.0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
            scaler.step(optimizer)
            scaler.update()

            batch_losses.append(float(loss.item()))
            if step % log_every == 0:
                logger.info(
                    f"Epoch {epoch:04d} Step {step:05d} "
                    f"TrainLoss {np.mean(batch_losses):.6e} "
                    f"W_ext={model.W_ext.item():.6f} W_inner={model.W_inner.item():.6f}"
                )

        train_loss = float(np.mean(batch_losses))
        val_loss, val_r2 = evaluate_model(model, val_loader, device=device, loss_fn=loss_fn, use_amp=use_amp)
        test_loss, test_r2 = evaluate_model(model, test_loader, device=device, loss_fn=loss_fn, use_amp=use_amp)

        logger.info(
            f"Epoch {epoch:04d} | Train {train_loss:.6e} | Val {val_loss:.6e} | "
            f"Test {test_loss:.6e} | Val R2 {val_r2:.6f} | Test R2 {test_r2:.6f} | "
            f"W_ext {model.W_ext.item():.6f} | W_inner {model.W_inner.item():.6f}"
        )

        is_best = val_loss < best_val_loss
        if is_best:
            best_val_loss = val_loss

        state = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "inner_feature_stats": stats.to_dict(),
            "environment_feature_config": env_cfg.to_dict(),
            "feature_names": feature_names,
            "config": cfg,
            "best_val_loss": best_val_loss,
        }
        torch.save(state, last_ckpt)
        if is_best:
            torch.save(state, best_ckpt)
            logger.info(f"Saved best checkpoint at epoch {epoch}: {best_ckpt}")

    importance = model.input_weight_importance(feature_names)
    save_feature_importance_csv(importance, os.path.join(args.output_dir, "feature_importance.csv"))
    plot_feature_importance(
        importance,
        os.path.join(args.output_dir, "feature_importance.png"),
        top_k=int(cfg.get("analysis", {}).get("importance_top_k", 32)),
    )
    logger.info("Saved feature importance CSV and horizontal bar chart.")
    logger.info("Training completed")


if __name__ == "__main__":
    main()
