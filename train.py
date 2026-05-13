"""Training loop for physics-discovery model (no explicit tau input)."""

from __future__ import annotations

import argparse
import json
import math
import os
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, WeightedRandomSampler

try:
    from torch.utils.tensorboard import SummaryWriter
except ImportError:  # pragma: no cover
    SummaryWriter = None

from data.dataset import build_splits, load_npz, split_indices
from models.physics_velocity_model import PhysicsDiscoveryModel
from utils.logger import create_logger
from utils.metrics import r2_np
from utils.physics import velocity_linear_mobility
from utils.repro import set_seed


def _safe_get(d: Dict[str, object], key: str, default: float) -> float:
    return float(d[key]) if key in d else float(default)


def _safe_prefetch(prefetch_factor: int, num_workers: int) -> int | None:
    if num_workers <= 0:
        return None
    return max(2, int(prefetch_factor))


def make_loader(
    dataset,
    batch_size: int,
    shuffle: bool,
    num_workers: int,
    pin_memory: bool,
    prefetch_factor: int,
    persistent_workers: bool,
    sampler: WeightedRandomSampler | None = None,
) -> DataLoader:
    kwargs = {
        "dataset": dataset,
        "batch_size": batch_size,
        "num_workers": num_workers,
        "pin_memory": pin_memory,
    }
    if sampler is None:
        kwargs["shuffle"] = shuffle
    else:
        kwargs["sampler"] = sampler
        kwargs["shuffle"] = False
    pf = _safe_prefetch(prefetch_factor=prefetch_factor, num_workers=num_workers)
    if pf is not None:
        kwargs["prefetch_factor"] = pf
        kwargs["persistent_workers"] = persistent_workers
    return DataLoader(**kwargs)


class RobustRegressionLoss(nn.Module):
    def __init__(
        self,
        name: str,
        huber_delta: float,
        charbonnier_eps: float,
    ) -> None:
        super().__init__()
        self.name = str(name).lower()
        self.huber_delta = float(max(1e-8, huber_delta))
        self.charbonnier_eps = float(max(1e-12, charbonnier_eps))

        if self.name == "mse":
            self._base_loss = nn.MSELoss()
        elif self.name == "huber":
            if hasattr(nn, "HuberLoss"):
                self._base_loss = nn.HuberLoss(delta=self.huber_delta)
            else:  # pragma: no cover - older torch fallback
                self._base_loss = nn.SmoothL1Loss(beta=self.huber_delta)
        elif self.name == "smooth_l1":
            self._base_loss = nn.SmoothL1Loss(beta=self.huber_delta)
        elif self.name == "charbonnier":
            self._base_loss = None
        else:
            raise ValueError(f"Unsupported loss.name='{name}'. Use mse|huber|smooth_l1|charbonnier.")

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if self.name == "charbonnier":
            diff = pred - target
            eps2 = self.charbonnier_eps * self.charbonnier_eps
            return torch.mean(torch.sqrt(diff * diff + eps2) - self.charbonnier_eps)
        return self._base_loss(pred, target)


def build_loss_fn(train_cfg: Dict[str, object]) -> nn.Module:
    loss_cfg = train_cfg.get("loss", {})
    if isinstance(loss_cfg, dict):
        loss_name = str(loss_cfg.get("name", "mse"))
        huber_delta = float(loss_cfg.get("huber_delta", 1.0))
        charbonnier_eps = float(loss_cfg.get("charbonnier_eps", 1e-3))
    else:
        loss_name = str(loss_cfg)
        huber_delta = 1.0
        charbonnier_eps = 1e-3
    return RobustRegressionLoss(
        name=loss_name,
        huber_delta=huber_delta,
        charbonnier_eps=charbonnier_eps,
    )


def build_tau_ext_stratified_sampler(
    tau_ext_train: np.ndarray,
    num_samples: int,
    num_bins: int,
    power: float,
    use_abs: bool,
) -> WeightedRandomSampler | None:
    if tau_ext_train.size == 0:
        return None
    num_bins = int(max(2, num_bins))
    power = float(max(0.0, power))
    values = np.abs(tau_ext_train) if use_abs else tau_ext_train
    vmin = float(values.min())
    vmax = float(values.max())
    if not np.isfinite(vmin) or not np.isfinite(vmax) or abs(vmax - vmin) < 1e-12:
        return None

    edges = np.linspace(vmin, vmax, num_bins + 1, dtype=np.float64)
    bin_ids = np.digitize(values, bins=edges[1:-1], right=False).astype(np.int64)
    counts = np.bincount(bin_ids, minlength=num_bins).astype(np.float64)
    counts[counts < 1.0] = 1.0
    weights_np = np.power(1.0 / counts[bin_ids], power)
    weights = torch.as_tensor(weights_np, dtype=torch.double)
    return WeightedRandomSampler(weights=weights, num_samples=int(num_samples), replacement=True)


def build_lr_scheduler(
    optimizer: torch.optim.Optimizer,
    train_cfg: Dict[str, object],
    epochs: int,
) -> tuple[torch.optim.lr_scheduler.LRScheduler | torch.optim.lr_scheduler.ReduceLROnPlateau | None, str]:
    scheduler_cfg = train_cfg.get("scheduler", {})
    if isinstance(scheduler_cfg, dict):
        name = str(scheduler_cfg.get("name", "none")).lower()
    else:
        name = str(scheduler_cfg).lower()
        scheduler_cfg = {}

    if name in {"none", "off", "disabled", ""}:
        return None, "none"

    if name in {"warmup_cosine", "cosine", "cosine_warmup"}:
        warmup_epochs = int(scheduler_cfg.get("warmup_epochs", max(1, epochs // 20)))
        warmup_epochs = max(0, min(warmup_epochs, max(0, epochs - 1)))
        warmup_init_ratio = float(scheduler_cfg.get("warmup_init_ratio", 0.2))
        min_lr_ratio = float(scheduler_cfg.get("min_lr_ratio", 0.05))
        warmup_init_ratio = min(max(warmup_init_ratio, 0.0), 1.0)
        min_lr_ratio = min(max(min_lr_ratio, 0.0), 1.0)

        def lr_lambda(epoch_idx: int) -> float:
            epoch_1b = epoch_idx + 1
            if warmup_epochs > 0 and epoch_1b <= warmup_epochs:
                alpha = epoch_1b / float(max(1, warmup_epochs))
                return warmup_init_ratio + alpha * (1.0 - warmup_init_ratio)
            denom = max(1, epochs - warmup_epochs)
            progress = (epoch_1b - warmup_epochs) / float(denom)
            progress = min(max(progress, 0.0), 1.0)
            cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
            return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)
        return scheduler, "epoch"

    if name in {"plateau", "reduce_on_plateau"}:
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="min",
            factor=float(scheduler_cfg.get("factor", 0.5)),
            patience=int(scheduler_cfg.get("patience", 10)),
            threshold=float(scheduler_cfg.get("threshold", 1e-4)),
            min_lr=float(scheduler_cfg.get("min_lr", 1e-6)),
        )
        return scheduler, "plateau"

    raise ValueError(f"Unsupported scheduler.name='{name}'. Use none|warmup_cosine|plateau.")


def evaluate_model(
    model: PhysicsDiscoveryModel,
    loader: DataLoader,
    device: torch.device,
    use_amp: bool,
    loss_fn: nn.Module,
) -> Tuple[float, float]:
    model.eval()
    losses = []
    y_true = []
    y_pred = []
    autocast_dtype = torch.float16 if device.type == "cuda" else torch.float32
    with torch.no_grad():
        for xb, yb in loader:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, dtype=autocast_dtype, enabled=use_amp):
                pred = model(xb)
                loss = loss_fn(pred, yb)
            losses.append(float(loss.item()))
            y_true.append(yb.detach().cpu().numpy())
            y_pred.append(pred.detach().cpu().numpy())

    y_true_np = np.concatenate(y_true, axis=0).reshape(-1)
    y_pred_np = np.concatenate(y_pred, axis=0).reshape(-1)
    return float(np.mean(losses)), float(r2_np(y_true_np, y_pred_np))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train physics-discovery model.")
    parser.add_argument("--config", type=str, default="configs/default_config.json", help="Config JSON path.")
    parser.add_argument("--dataset-path", type=str, default=None, help="Override dataset path.")
    parser.add_argument("--output-dir", type=str, default="artifacts/runs/base", help="Output run dir.")
    parser.add_argument(
        "--resume-from",
        type=str,
        default=None,
        help="Optional checkpoint path to warm-start model/optimizer states.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    with open(args.config, "r", encoding="utf-8-sig") as f:
        cfg = json.load(f)
    if args.dataset_path is not None:
        cfg["dataset"]["path"] = args.dataset_path

    set_seed(int(cfg["seed"]))
    os.makedirs(args.output_dir, exist_ok=True)
    logger = create_logger(args.output_dir)
    writer = SummaryWriter(log_dir=os.path.join(args.output_dir, "tb")) if SummaryWriter is not None else None
    if writer is None:
        logger.warning("tensorboard is not installed; TensorBoard logging is disabled.")

    device_name = cfg.get("device", "cuda")
    if device_name == "cuda" and not torch.cuda.is_available():
        device_name = "cpu"
    device = torch.device(device_name)

    data = load_npz(cfg["dataset"]["path"])
    n_total = data["v"].shape[0]
    train_idx, _, test_idx = split_indices(
        n=n_total,
        val_ratio=float(cfg["dataset"]["val_ratio"]),
        test_ratio=float(cfg["dataset"]["test_ratio"]),
        seed=int(cfg["seed"]),
    )
    train_set, val_set, test_set, norm_stats = build_splits(
        data=data,
        val_ratio=float(cfg["dataset"]["val_ratio"]),
        test_ratio=float(cfg["dataset"]["test_ratio"]),
        seed=int(cfg["seed"]),
        normalize_keys=list(cfg["dataset"]["normalize_keys"]),
    )

    with open(os.path.join(args.output_dir, "norm_stats.json"), "w", encoding="utf-8") as f:
        json.dump(norm_stats.to_dict(), f, indent=2)

    train_cfg = cfg["train"]
    stratified_cfg = train_cfg.get("stratified_sampling", {})
    train_sampler = None
    if isinstance(stratified_cfg, dict) and bool(stratified_cfg.get("enabled", False)) and "tau_ext" in data:
        train_sampler = build_tau_ext_stratified_sampler(
            tau_ext_train=data["tau_ext"][train_idx],
            num_samples=len(train_set),
            num_bins=int(stratified_cfg.get("num_bins", 16)),
            power=float(stratified_cfg.get("power", 1.0)),
            use_abs=bool(stratified_cfg.get("use_abs", False)),
        )
        if train_sampler is not None:
            logger.info(
                "Enabled tau_ext stratified sampling: "
                f"bins={int(stratified_cfg.get('num_bins', 16))}, "
                f"power={float(stratified_cfg.get('power', 1.0)):.3f}, "
                f"use_abs={bool(stratified_cfg.get('use_abs', False))}"
            )
        else:
            logger.warning("tau_ext stratified sampling requested but skipped due to degenerate tau_ext distribution.")

    train_loader = make_loader(
        dataset=train_set,
        batch_size=int(cfg["dataset"]["batch_size"]),
        shuffle=train_sampler is None,
        num_workers=int(cfg["dataset"]["num_workers"]),
        pin_memory=bool(cfg["dataset"]["pin_memory"]),
        prefetch_factor=int(cfg["dataset"]["prefetch_factor"]),
        persistent_workers=bool(cfg["dataset"]["persistent_workers"]),
        sampler=train_sampler,
    )
    val_loader = make_loader(
        dataset=val_set,
        batch_size=int(cfg["dataset"]["batch_size"]),
        shuffle=False,
        num_workers=int(cfg["dataset"]["num_workers"]),
        pin_memory=bool(cfg["dataset"]["pin_memory"]),
        prefetch_factor=int(cfg["dataset"]["prefetch_factor"]),
        persistent_workers=bool(cfg["dataset"]["persistent_workers"]),
    )
    test_loader = make_loader(
        dataset=test_set,
        batch_size=int(cfg["dataset"]["batch_size"]),
        shuffle=False,
        num_workers=int(cfg["dataset"]["num_workers"]),
        pin_memory=bool(cfg["dataset"]["pin_memory"]),
        prefetch_factor=int(cfg["dataset"]["prefetch_factor"]),
        persistent_workers=bool(cfg["dataset"]["persistent_workers"]),
    )

    # Metadata from dataset to parameterize basis expansion.
    box_lx = float(data.get("meta_box_lx", np.array([256.0], dtype=np.float32))[0])
    box_ly = float(data.get("meta_box_ly", np.array([256.0], dtype=np.float32))[0])
    core_eps = float(data.get("meta_core_eps", np.array([1e-3], dtype=np.float32))[0])

    model = PhysicsDiscoveryModel(
        box_lx=box_lx,
        box_ly=box_ly,
        core_eps=core_eps,
        fourier_order=int(cfg["model"]["fourier_order"]),
        hidden_dim=int(cfg["model"]["hidden_dim"]),
        depth=int(cfg["model"]["depth"]),
        dropout=float(cfg["model"]["dropout"]),
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(cfg["train"]["lr"]),
        weight_decay=float(cfg["train"]["weight_decay"]),
    )
    loss_fn = build_loss_fn(train_cfg)

    # Physics-discovery regularization.
    w_l1 = _safe_get(train_cfg, "w_l1_sparse", 1e-6)
    w_asym = _safe_get(train_cfg, "w_asymptotic", 1e-3)
    asymptotic_r2_threshold = _safe_get(train_cfg, "asymptotic_r2_threshold", 1.0e4)

    use_amp = bool(train_cfg["amp"]) and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_val_loss = float("inf")
    best_ckpt = os.path.join(args.output_dir, "best_model.pt")
    last_ckpt = os.path.join(args.output_dir, "last_model.pt")

    epochs = int(train_cfg["epochs"])
    scheduler, scheduler_step_mode = build_lr_scheduler(optimizer=optimizer, train_cfg=train_cfg, epochs=epochs)

    log_every = int(train_cfg["log_every"])
    grad_clip = float(train_cfg["grad_clip_norm"])
    autocast_dtype = torch.float16 if device.type == "cuda" else torch.float32
    start_epoch = 1

    if args.resume_from is not None:
        if not os.path.exists(args.resume_from):
            raise FileNotFoundError(f"Resume checkpoint not found: {args.resume_from}")
        resume_ckpt = torch.load(args.resume_from, map_location="cpu")
        model.load_state_dict(resume_ckpt["model_state_dict"])
        if "optimizer_state_dict" in resume_ckpt:
            optimizer.load_state_dict(resume_ckpt["optimizer_state_dict"])
        if scheduler is not None and "scheduler_state_dict" in resume_ckpt and resume_ckpt["scheduler_state_dict"] is not None:
            scheduler.load_state_dict(resume_ckpt["scheduler_state_dict"])
        start_epoch = int(resume_ckpt.get("epoch", 0)) + 1
        best_val_loss = float(resume_ckpt.get("best_val_loss", best_val_loss))
        if (
            scheduler is not None
            and "scheduler_state_dict" not in resume_ckpt
            and scheduler_step_mode == "epoch"
            and start_epoch > 1
        ):
            for _ in range(1, start_epoch):
                scheduler.step()
        logger.info(
            f"Resume training from {args.resume_from}, start_epoch={start_epoch}, best_val_loss={best_val_loss:.6e}"
        )

    logger.info("Start training")
    logger.info(f"Device: {device}")
    logger.info(f"Samples train/val/test: {len(train_set)}/{len(val_set)}/{len(test_set)}")
    logger.info(f"AMP enabled: {use_amp}")
    logger.info(f"Training loss: {loss_fn.__class__.__name__}")
    logger.info(f"Scheduler mode: {scheduler_step_mode}")
    if "tau_ext" in data:
        tau_std = float(data["tau_ext"][test_idx].std())
        v_std = float(data["v"][test_idx].std())
        logger.info(f"Test std: tau_ext={tau_std:.6e}, v={v_std:.6e}")
        if tau_std < 1e-8:
            logger.warning("tau_ext has near-zero variance on test split, which limits learnable global response.")

        tau_base = velocity_linear_mobility(
            tau_ext=data["tau_ext"][test_idx],
            tau_int_local=np.zeros_like(data["tau_ext"][test_idx], dtype=np.float32),
            tau_image_field=np.zeros_like(data["tau_ext"][test_idx], dtype=np.float32),
            mobility=float(data.get("meta_mobility", np.array([1.0], dtype=np.float32))[0]),
            burgers=float(data.get("meta_burgers", np.array([1.0], dtype=np.float32))[0]),
            s1=data["s1"][test_idx],
            use_dislocation_sign=bool(float(data.get("meta_velocity_legacy_flag", np.array([0.0], dtype=np.float32))[0]) > 0.5),
        )
        baseline_r2 = r2_np(data["v"][test_idx], tau_base)
        logger.info(f"Analytical baseline (tau_ext only) test R2: {baseline_r2:.6f}")

    for epoch in range(start_epoch, epochs + 1):
        model.train()
        batch_losses = []
        for step, (xb, yb) in enumerate(train_loader, start=1):
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=autocast_dtype, enabled=use_amp):
                out = model.forward_with_latents(xb)
                pred = out["v"]
                data_loss = loss_fn(pred, yb)

                # L1 sparsity on local+image branch weights.
                loss_l1 = model.l1_branch_penalty()

                # Asymptotic prior: when r^2 is large, tau_int_tilde -> 0.
                far_mask = (out["r2"] >= asymptotic_r2_threshold).float()
                denom = torch.sum(far_mask) + 1e-6
                loss_asym = torch.sum((out["tau_int_tilde"] ** 2) * far_mask) / denom

                loss = data_loss + w_l1 * loss_l1 + w_asym * loss_asym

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
                    f"W1={model.W1.item():.5f} W2={model.W2.item():.5f} W3={model.W3.item():.5f}"
                )

        train_loss = float(np.mean(batch_losses))
        val_loss, val_r2 = evaluate_model(model, val_loader, device=device, use_amp=use_amp, loss_fn=loss_fn)
        test_loss, test_r2 = evaluate_model(model, test_loader, device=device, use_amp=use_amp, loss_fn=loss_fn)
        if scheduler is not None:
            if scheduler_step_mode == "plateau":
                scheduler.step(val_loss)
            else:
                scheduler.step()
        current_lr = float(optimizer.param_groups[0]["lr"])

        if writer is not None:
            writer.add_scalar("loss/train", train_loss, epoch)
            writer.add_scalar("loss/val", val_loss, epoch)
            writer.add_scalar("loss/test", test_loss, epoch)
            writer.add_scalar("r2/val", val_r2, epoch)
            writer.add_scalar("r2/test", test_r2, epoch)
            writer.add_scalar("lr/main", current_lr, epoch)
            writer.add_scalar("params/W1", float(model.W1.item()), epoch)
            writer.add_scalar("params/W2", float(model.W2.item()), epoch)
            writer.add_scalar("params/W3", float(model.W3.item()), epoch)

        logger.info(
            f"Epoch {epoch:04d} | Train {train_loss:.6e} | Val {val_loss:.6e} | "
            f"Test {test_loss:.6e} | Val R2 {val_r2:.6f} | Test R2 {test_r2:.6f} | LR {current_lr:.6e}"
        )

        is_best = val_loss < best_val_loss
        if is_best:
            best_val_loss = val_loss

        state = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
            "norm_stats": norm_stats.to_dict(),
            "config": cfg,
            "best_val_loss": best_val_loss,
        }
        torch.save(state, last_ckpt)

        if is_best:
            torch.save(state, best_ckpt)
            logger.info(f"Saved best checkpoint at epoch {epoch}: {best_ckpt}")

    logger.info("Training completed")
    if writer is not None:
        writer.close()


if __name__ == "__main__":
    main()
