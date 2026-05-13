"""Prediction and visualization utilities for the privileged-skip model."""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
from dataclasses import dataclass
from typing import Dict, List, Mapping, Tuple

import matplotlib
import numpy as np
import torch
from torch.utils.data import DataLoader
from matplotlib.colors import Normalize, TwoSlopeNorm

from data.dataset import split_indices
from data.environment_features import (
    DislocationEnvironmentDataset,
    EnvironmentFeatureConfig,
    InnerFeatureStandardization,
    apply_inner_feature_standardization,
    build_environment_feature_table,
    compute_environment_features,
    fit_inner_feature_standardization,
    load_environment_npz,
)
from models.privileged_velocity_model import FeatureImportance, PrivilegedDislocationVelocityModel
from utils.metrics import r2_np
from utils.physics import tau_image, tau_internal, velocity_linear_mobility

matplotlib.use("Agg", force=True)
import matplotlib.pyplot as plt
from matplotlib import font_manager


LOG_PATTERN = re.compile(
    r"Epoch\s+(\d+)\s+\|\s+Train\s+([0-9eE+\-.]+)\s+\|\s+Val\s+([0-9eE+\-.]+)\s+\|\s+"
    r"Test\s+([0-9eE+\-.]+)\s+\|\s+Val R2\s+([0-9eE+\-.]+)\s+\|\s+Test R2\s+([0-9eE+\-.]+)"
)


@dataclass
class PrivilegedInferenceBundle:
    y_true: np.ndarray
    y_pred: np.ndarray
    tau_inner_tilde: np.ndarray
    signed_tau_ext: np.ndarray
    v_ext: np.ndarray
    v_inner: np.ndarray
    s_target: np.ndarray
    tau_ext: np.ndarray
    data_raw: Dict[str, np.ndarray]
    test_indices: np.ndarray
    model: PrivilegedDislocationVelocityModel
    config: Dict[str, object]
    env_config: EnvironmentFeatureConfig
    feature_stats: InnerFeatureStandardization
    feature_names: List[str]
    device: torch.device


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze privileged-skip run and export figures.")
    parser.add_argument("--run-dir", type=str, required=True, help="Run directory, e.g. artifacts/runs/privileged_v1")
    parser.add_argument("--dataset-path", type=str, required=True, help="Dataset npz path.")
    parser.add_argument("--checkpoint", type=str, default=None, help="Defaults to run-dir/best_model.pt.")
    parser.add_argument("--device", type=str, default="cuda", help="cuda or cpu.")
    parser.add_argument("--batch-size", type=int, default=16384, help="Inference batch size.")
    parser.add_argument("--num-workers", type=int, default=0, help="DataLoader workers for analysis.")
    parser.add_argument("--compare-samples", type=int, default=80, help="Rows in specific_case_comparison.txt.")
    parser.add_argument("--field-grid", type=int, default=181, help="Two-dislocation spatial grid resolution.")
    parser.add_argument("--plot-dpi", type=int, default=360, help="Figure DPI.")
    parser.add_argument("--quiver-stride", type=int, default=12, help="Velocity-field quiver stride.")
    parser.add_argument("--font-family", type=str, default="DejaVu Sans", help="Preferred matplotlib font.")
    parser.add_argument("--top-k", type=int, default=32, help="Top features in importance chart.")
    parser.add_argument("--s1-fixed", type=float, default=1.0, help="Target sign for spatial field plots.")
    parser.add_argument("--s2-fixed", type=float, default=1.0, help="Neighbor sign for spatial field plots.")
    return parser.parse_args()


def configure_matplotlib_fonts(font_family: str) -> None:
    preferred = [
        font_family,
        "Microsoft YaHei",
        "SimHei",
        "Noto Sans CJK SC",
        "WenQuanYi Zen Hei",
        "Arial Unicode MS",
        "DejaVu Sans",
    ]
    deduped: List[str] = []
    for name in preferred:
        if name and name not in deduped:
            deduped.append(name)
    installed = {f.name for f in font_manager.fontManager.ttflist}
    chosen = next((name for name in deduped if name in installed), "DejaVu Sans")
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["font.sans-serif"] = [chosen] + [x for x in deduped if x != chosen]
    plt.rcParams["axes.unicode_minus"] = False


def load_checkpoint(path: str) -> Mapping[str, object]:
    if not os.path.exists(path):
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def _build_model_from_checkpoint(
    ckpt: Mapping[str, object],
    feature_names: List[str],
    device: torch.device,
) -> PrivilegedDislocationVelocityModel:
    cfg = ckpt["config"]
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
    )
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)
    model.eval()
    return model


def _prepare_test_dataset(
    dataset_path: str,
    ckpt: Mapping[str, object],
) -> Tuple[DislocationEnvironmentDataset, Dict[str, np.ndarray], np.ndarray, EnvironmentFeatureConfig, InnerFeatureStandardization, List[str]]:
    cfg = ckpt["config"]
    data = load_environment_npz(dataset_path)
    env_state = ckpt.get("environment_feature_config", cfg.get("features", {}))
    env_cfg = EnvironmentFeatureConfig.from_dict(env_state)
    table = build_environment_feature_table(
        data=data,
        config=env_cfg,
        target_key=str(cfg["dataset"].get("target_key", "v")),
    )

    feature_names = [str(x) for x in ckpt.get("feature_names", table["feature_names"])]
    target = np.asarray(table["target"], dtype=np.float32)
    train_idx, _, test_idx = split_indices(
        n=target.shape[0],
        val_ratio=float(cfg["dataset"]["val_ratio"]),
        test_ratio=float(cfg["dataset"]["test_ratio"]),
        seed=int(cfg.get("seed", 42)),
    )

    if "inner_feature_stats" in ckpt:
        stats = InnerFeatureStandardization.from_dict(ckpt["inner_feature_stats"])
    else:
        stats = fit_inner_feature_standardization(
            np.asarray(table["inner_features"], dtype=np.float32),
            train_idx=train_idx,
            feature_names=feature_names,
        )
    inner_z = apply_inner_feature_standardization(np.asarray(table["inner_features"], dtype=np.float32), stats=stats)
    test_set = DislocationEnvironmentDataset(
        inner_z[test_idx],
        np.asarray(table["s_target"], dtype=np.float32)[test_idx],
        np.asarray(table["tau_ext"], dtype=np.float32)[test_idx],
        target[test_idx],
    )
    return test_set, data, test_idx, env_cfg, stats, feature_names


def _make_loader(
    dataset: DislocationEnvironmentDataset,
    batch_size: int,
    num_workers: int,
    device: torch.device,
) -> DataLoader:
    kwargs = {
        "dataset": dataset,
        "batch_size": int(batch_size),
        "shuffle": False,
        "num_workers": int(max(0, num_workers)),
        "pin_memory": device.type == "cuda",
    }
    if num_workers > 0:
        kwargs["prefetch_factor"] = 2
        kwargs["persistent_workers"] = True
    return DataLoader(**kwargs)


def load_privileged_inference_bundle(
    dataset_path: str,
    checkpoint_path: str,
    device_name: str,
    batch_size: int,
    num_workers: int,
) -> PrivilegedInferenceBundle:
    ckpt = load_checkpoint(checkpoint_path)
    device = torch.device("cuda" if device_name == "cuda" and torch.cuda.is_available() else "cpu")
    test_set, data, test_idx, env_cfg, stats, feature_names = _prepare_test_dataset(dataset_path, ckpt)
    model = _build_model_from_checkpoint(ckpt, feature_names=feature_names, device=device)

    def _infer(loader_workers: int) -> Tuple[List[np.ndarray], ...]:
        loader = _make_loader(test_set, batch_size=batch_size, num_workers=loader_workers, device=device)
        y_true: List[np.ndarray] = []
        y_pred: List[np.ndarray] = []
        tau_inner: List[np.ndarray] = []
        signed_tau_ext: List[np.ndarray] = []
        v_ext: List[np.ndarray] = []
        v_inner: List[np.ndarray] = []
        s_target: List[np.ndarray] = []
        tau_ext: List[np.ndarray] = []

        with torch.no_grad():
            for xb, yb in loader:
                inner = xb["inner_features"].to(device, non_blocking=True)
                s_batch = xb["s_target"].to(device, non_blocking=True)
                tau_batch = xb["tau_ext"].to(device, non_blocking=True)
                with torch.cuda.amp.autocast(enabled=device.type == "cuda"):
                    out = model.forward_with_latents(inner, s_target=s_batch, tau_ext=tau_batch)
                    ext = model.W_ext * out["signed_tau_ext"]
                    inner_contrib = model.W_inner * out["tau_inner_tilde"]

                y_true.append(yb.detach().cpu().numpy())
                y_pred.append(out["v"].detach().cpu().numpy())
                tau_inner.append(out["tau_inner_tilde"].detach().cpu().numpy())
                signed_tau_ext.append(out["signed_tau_ext"].detach().cpu().numpy())
                v_ext.append(ext.detach().cpu().numpy())
                v_inner.append(inner_contrib.detach().cpu().numpy())
                s_target.append(s_batch.detach().cpu().numpy())
                tau_ext.append(tau_batch.detach().cpu().numpy())
        return y_true, y_pred, tau_inner, signed_tau_ext, v_ext, v_inner, s_target, tau_ext

    try:
        arrays = _infer(num_workers)
    except RuntimeError as exc:
        if num_workers > 0 and "DataLoader worker" in str(exc):
            print("Warning: DataLoader worker failed during analysis; falling back to num_workers=0.")
            arrays = _infer(0)
        else:
            raise

    y_true, y_pred, tau_inner, signed_tau_ext, v_ext, v_inner, s_target, tau_ext = [
        np.concatenate(parts, axis=0).reshape(-1) for parts in arrays
    ]
    return PrivilegedInferenceBundle(
        y_true=y_true,
        y_pred=y_pred,
        tau_inner_tilde=tau_inner,
        signed_tau_ext=signed_tau_ext,
        v_ext=v_ext,
        v_inner=v_inner,
        s_target=s_target,
        tau_ext=tau_ext,
        data_raw=data,
        test_indices=test_idx,
        model=model,
        config=ckpt["config"],
        env_config=env_cfg,
        feature_stats=stats,
        feature_names=feature_names,
        device=device,
    )


def compute_metrics(bundle: PrivilegedInferenceBundle) -> Dict[str, float]:
    residual = bundle.y_pred - bundle.y_true
    mse = float(np.mean(residual * residual))
    mae = float(np.mean(np.abs(residual)))
    rmse = float(np.sqrt(mse))
    denom = np.maximum(np.abs(bundle.y_true), 1.0e-8)
    mape = float(np.mean(np.abs(residual) / denom) * 100.0)
    return {
        "test_mse": mse,
        "test_rmse": rmse,
        "test_mae": mae,
        "test_mape_percent": mape,
        "test_r2": float(r2_np(bundle.y_true, bundle.y_pred)),
        "W_ext": float(bundle.model.W_ext.detach().cpu()),
        "W_inner": float(bundle.model.W_inner.detach().cpu()),
    }


def save_metrics_json(metrics: Dict[str, float], out_dir: str) -> str:
    out_path = os.path.join(out_dir, "privileged_eval_metrics.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    return out_path


def write_predictions_csv(bundle: PrivilegedInferenceBundle, out_dir: str) -> str:
    out_path = os.path.join(out_dir, "privileged_predictions.csv")
    raw = bundle.data_raw
    if "tau_ext" in raw:
        n_total = int(np.asarray(raw["tau_ext"]).shape[0])
    else:
        n_total = int(np.max(bundle.test_indices) + 1)
    optional_keys = [
        "x_geom",
        "y_geom",
        "s1",
        "s2",
        "tau_int_local",
        "tau_image",
        "tau_int",
    ]
    valid_optional = [
        key
        for key in optional_keys
        if key in raw and np.asarray(raw[key]).ndim == 1 and np.asarray(raw[key]).shape[0] == n_total
    ]

    header = [
        "local_test_id",
        "global_id",
        "s_target",
        "tau_ext",
        "signed_tau_ext",
        "tau_inner_tilde",
        "v_ext",
        "v_inner",
        "v_pred",
        "v_true",
        "residual",
        "abs_error",
        *valid_optional,
    ]
    with open(out_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        for i, g in enumerate(bundle.test_indices):
            residual = float(bundle.y_pred[i] - bundle.y_true[i])
            row = [
                int(i),
                int(g),
                float(bundle.s_target[i]),
                float(bundle.tau_ext[i]),
                float(bundle.signed_tau_ext[i]),
                float(bundle.tau_inner_tilde[i]),
                float(bundle.v_ext[i]),
                float(bundle.v_inner[i]),
                float(bundle.y_pred[i]),
                float(bundle.y_true[i]),
                residual,
                abs(residual),
            ]
            row.extend(float(raw[key][g]) for key in valid_optional)
            writer.writerow(row)
    return out_path


def parse_train_log(log_path: str) -> Dict[str, List[float]]:
    history = {
        "epochs": [],
        "train_loss": [],
        "val_loss": [],
        "test_loss": [],
        "val_r2": [],
        "test_r2": [],
    }
    if not os.path.exists(log_path):
        return history
    with open(log_path, "r", encoding="utf-8") as f:
        for line in f:
            match = LOG_PATTERN.search(line)
            if match is None:
                continue
            history["epochs"].append(int(match.group(1)))
            history["train_loss"].append(float(match.group(2)))
            history["val_loss"].append(float(match.group(3)))
            history["test_loss"].append(float(match.group(4)))
            history["val_r2"].append(float(match.group(5)))
            history["test_r2"].append(float(match.group(6)))
    return history


def plot_training_curves(history: Dict[str, List[float]], out_dir: str, dpi: int) -> None:
    if len(history["epochs"]) == 0:
        return
    epochs = np.asarray(history["epochs"])

    plt.figure(figsize=(8, 5))
    plt.plot(epochs, history["train_loss"], label="Train")
    plt.plot(epochs, history["val_loss"], label="Val")
    plt.plot(epochs, history["test_loss"], label="Test")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Privileged Model Training Loss")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "privileged_training_loss.png"), dpi=dpi)
    plt.close()

    plt.figure(figsize=(8, 5))
    plt.plot(epochs, history["val_r2"], label="Val R2")
    plt.plot(epochs, history["test_r2"], label="Test R2")
    plt.xlabel("Epoch")
    plt.ylabel("R2")
    plt.title("Privileged Model R2")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "privileged_training_r2.png"), dpi=dpi)
    plt.close()


def plot_prediction_figures(bundle: PrivilegedInferenceBundle, out_dir: str, dpi: int) -> None:
    residual = bundle.y_pred - bundle.y_true
    metrics = compute_metrics(bundle)
    lo = float(min(bundle.y_true.min(), bundle.y_pred.min()))
    hi = float(max(bundle.y_true.max(), bundle.y_pred.max()))

    plt.figure(figsize=(6.2, 6.0))
    plt.scatter(bundle.y_true, bundle.y_pred, s=4, alpha=0.25, edgecolors="none")
    plt.plot([lo, hi], [lo, hi], "r--", linewidth=1.2)
    plt.xlabel("True velocity")
    plt.ylabel("Predicted velocity")
    plt.title(f"Prediction Scatter (R2={metrics['test_r2']:.4f}, RMSE={metrics['test_rmse']:.3e})")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "privileged_pred_vs_true_scatter.png"), dpi=dpi)
    plt.close()

    plt.figure(figsize=(8, 5))
    plt.hist(residual, bins=120, alpha=0.85, color="#4c78a8")
    plt.xlabel("Residual (pred - true)")
    plt.ylabel("Count")
    plt.title("Privileged Model Residual Distribution")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "privileged_residual_hist.png"), dpi=dpi)
    plt.close()

    plt.figure(figsize=(8, 5))
    plt.scatter(bundle.tau_ext, residual, s=4, alpha=0.25, edgecolors="none")
    plt.axhline(0.0, color="r", linestyle="--", linewidth=1.0)
    plt.xlabel(r"$\tau_{ext}$")
    plt.ylabel("Residual (pred - true)")
    plt.title(r"Residual vs External Stress")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "privileged_residual_vs_tau_ext.png"), dpi=dpi)
    plt.close()

    fig, axs = plt.subplots(1, 2, figsize=(12, 5))
    axs[0].scatter(bundle.v_ext, bundle.v_inner, c=bundle.y_true, s=5, alpha=0.35, cmap="coolwarm")
    axs[0].set_xlabel(r"External contribution $W_{ext}s\tau_{ext}$")
    axs[0].set_ylabel(r"Internal contribution $W_{inner}\tilde{\tau}_{inner}$")
    axs[0].set_title("Velocity Contribution Decomposition")
    axs[0].grid(alpha=0.25)

    axs[1].scatter(bundle.tau_inner_tilde, bundle.y_true - bundle.v_ext, s=5, alpha=0.35, edgecolors="none")
    axs[1].set_xlabel(r"$\tilde{\tau}_{inner}$")
    axs[1].set_ylabel(r"True velocity minus external contribution")
    axs[1].set_title("Internal Detector Alignment")
    axs[1].grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "privileged_contribution_decomposition.png"), dpi=dpi)
    plt.close(fig)

    raw = bundle.data_raw
    if "x_geom" in raw and "y_geom" in raw:
        g = bundle.test_indices
        r = np.sqrt(raw["x_geom"][g] * raw["x_geom"][g] + raw["y_geom"][g] * raw["y_geom"][g])
        plt.figure(figsize=(8, 5))
        plt.scatter(r, np.abs(residual), s=4, alpha=0.25, edgecolors="none")
        plt.xlabel("Neighbor distance r")
        plt.ylabel("Absolute error")
        plt.title("Absolute Error vs Target-Neighbor Distance")
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, "privileged_abs_error_vs_distance.png"), dpi=dpi)
        plt.close()


def write_specific_case_comparison(bundle: PrivilegedInferenceBundle, out_dir: str, n_rows: int) -> str:
    residual = bundle.y_pred - bundle.y_true
    n = residual.shape[0]
    n_rows = min(max(1, int(n_rows)), n)
    n_hard = min(n_rows // 2, n)
    hard = np.argsort(np.abs(residual))[::-1][:n_hard]
    rng = np.random.default_rng(2026)
    remain = np.setdiff1d(np.arange(n, dtype=np.int64), hard, assume_unique=False)
    n_extra = min(n_rows - hard.size, remain.size)
    extra = rng.choice(remain, size=n_extra, replace=False) if n_extra > 0 else np.array([], dtype=np.int64)
    chosen = np.concatenate([hard, extra])

    raw = bundle.data_raw
    optional = [key for key in ["x_geom", "y_geom", "s1", "s2", "tau_int_local", "tau_image"] if key in raw]
    out_path = os.path.join(out_dir, "privileged_specific_case_comparison.txt")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(
            "local_id global_id s_target tau_ext signed_tau_ext tau_inner_tilde v_ext v_inner "
            "v_pred v_true residual abs_error"
        )
        for key in optional:
            f.write(f" {key}")
        f.write("\n")
        for i in chosen:
            g = int(bundle.test_indices[i])
            f.write(
                f"{int(i):7d} {g:8d} {bundle.s_target[i]: .6e} {bundle.tau_ext[i]: .6e} "
                f"{bundle.signed_tau_ext[i]: .6e} {bundle.tau_inner_tilde[i]: .6e} "
                f"{bundle.v_ext[i]: .6e} {bundle.v_inner[i]: .6e} "
                f"{bundle.y_pred[i]: .6e} {bundle.y_true[i]: .6e} "
                f"{residual[i]: .6e} {abs(residual[i]): .6e}"
            )
            for key in optional:
                f.write(f" {float(raw[key][g]): .6e}")
            f.write("\n")
    return out_path


def _feature_group_name(name: str) -> str:
    if name.startswith("moment_0"):
        return "zero_moment"
    if name.startswith("moment_1"):
        return "dipole_moment"
    if name.startswith("moment_2"):
        return "quadrupole_moment"
    if name.startswith("moment_3"):
        return "octupole_moment"
    if "nn" in name and "inv_r2a" in name:
        if "dx_" in name:
            return "near_field_x_projection"
        if "dy_" in name:
            return "near_field_y_projection"
        return "near_field_inverse_distance"
    return "other"


def _build_analysis_feature_dataset(bundle: PrivilegedInferenceBundle) -> DislocationEnvironmentDataset:
    raw = bundle.data_raw
    table = build_environment_feature_table(
        data=raw,
        config=bundle.env_config,
        target_key=str(bundle.config["dataset"].get("target_key", "v")),
    )
    inner = apply_inner_feature_standardization(np.asarray(table["inner_features"], dtype=np.float32), bundle.feature_stats)
    idx = bundle.test_indices
    return DislocationEnvironmentDataset(
        inner[idx],
        np.asarray(table["s_target"], dtype=np.float32)[idx],
        np.asarray(table["tau_ext"], dtype=np.float32)[idx],
        np.asarray(table["target"], dtype=np.float32)[idx],
    )


def permutation_importance(
    bundle: PrivilegedInferenceBundle,
    max_samples: int = 20000,
    batch_size: int = 16384,
    seed: int = 2026,
) -> FeatureImportance:
    """Measure physical feature importance by validation MSE increase."""

    dataset = _build_analysis_feature_dataset(bundle)
    n_total = len(dataset)
    rng = np.random.default_rng(seed)
    if n_total > max_samples:
        idx = np.sort(rng.choice(n_total, size=int(max_samples), replace=False))
        inner = dataset.inner_features[idx].clone()
        s_target = dataset.s_target[idx].clone()
        tau_ext = dataset.tau_ext[idx].clone()
        target = dataset.target[idx].clone()
    else:
        inner = dataset.inner_features.clone()
        s_target = dataset.s_target.clone()
        tau_ext = dataset.tau_ext.clone()
        target = dataset.target.clone()

    def _mse(x: torch.Tensor) -> float:
        losses: List[float] = []
        with torch.no_grad():
            for start in range(0, x.shape[0], batch_size):
                end = min(start + batch_size, x.shape[0])
                xb = x[start:end].to(bundle.device)
                sb = s_target[start:end].to(bundle.device)
                tb = tau_ext[start:end].to(bundle.device)
                yb = target[start:end].to(bundle.device)
                with torch.cuda.amp.autocast(enabled=bundle.device.type == "cuda"):
                    pred = bundle.model(xb, s_target=sb, tau_ext=tb)
                    loss = torch.mean((pred - yb) ** 2)
                losses.append(float(loss.detach().cpu()) * float(end - start))
        return float(np.sum(losses) / x.shape[0])

    base_mse = _mse(inner)
    scores = np.zeros(len(bundle.feature_names), dtype=np.float64)
    for j in range(len(bundle.feature_names)):
        x_perm = inner.clone()
        perm = torch.as_tensor(rng.permutation(x_perm.shape[0]), dtype=torch.long)
        x_perm[:, j] = x_perm[perm, j]
        scores[j] = max(0.0, _mse(x_perm) - base_mse)
    return FeatureImportance(names=list(bundle.feature_names), scores=scores)


def gradient_x_input_importance(
    bundle: PrivilegedInferenceBundle,
    max_samples: int = 20000,
    batch_size: int = 8192,
    seed: int = 2026,
) -> FeatureImportance:
    dataset = _build_analysis_feature_dataset(bundle)
    n_total = len(dataset)
    rng = np.random.default_rng(seed)
    if n_total > max_samples:
        idx = np.sort(rng.choice(n_total, size=int(max_samples), replace=False))
        inner = dataset.inner_features[idx].clone()
        s_target = dataset.s_target[idx].clone()
        tau_ext = dataset.tau_ext[idx].clone()
    else:
        inner = dataset.inner_features.clone()
        s_target = dataset.s_target.clone()
        tau_ext = dataset.tau_ext.clone()

    accum = np.zeros(len(bundle.feature_names), dtype=np.float64)
    n_seen = 0
    bundle.model.eval()
    for start in range(0, inner.shape[0], batch_size):
        end = min(start + batch_size, inner.shape[0])
        xb = inner[start:end].to(bundle.device).detach().requires_grad_(True)
        sb = s_target[start:end].to(bundle.device)
        tb = tau_ext[start:end].to(bundle.device)
        out = bundle.model.forward_with_latents(xb, s_target=sb, tau_ext=tb)
        score = out["tau_inner_tilde"].sum()
        grad = torch.autograd.grad(score, xb, retain_graph=False, create_graph=False)[0]
        contrib = torch.abs(grad * xb).detach().mean(dim=0).cpu().numpy()
        accum += contrib.astype(np.float64) * float(end - start)
        n_seen += end - start
    return FeatureImportance(names=list(bundle.feature_names), scores=accum / max(1, n_seen))


def _write_importance_csv(
    importances: Dict[str, FeatureImportance],
    gates: FeatureImportance,
    out_path: str,
) -> None:
    rows: List[List[object]] = []
    names = importances[next(iter(importances))].names
    gate_map = dict(zip(gates.names, gates.scores))
    for name in names:
        row = [name, _feature_group_name(name), float(gate_map.get(name, np.nan))]
        for importance in importances.values():
            score_map = dict(zip(importance.names, importance.scores))
            row.append(float(score_map.get(name, np.nan)))
        rows.append(row)
    primary_name = next(iter(importances))
    primary_idx = 3
    rows.sort(key=lambda x: float(x[primary_idx]), reverse=True)
    with open(out_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["feature", "group", "feature_gate", *importances.keys()])
        writer.writerows(rows)


def _plot_importance_bar(
    importance: FeatureImportance,
    out_path: str,
    top_k: int,
    xlabel: str,
    title: str,
    dpi: int,
) -> None:
    top = importance.topk(top_k)
    names = top.names[::-1]
    scores = top.scores[::-1]
    height = max(5.0, 0.3 * len(names) + 1.5)
    plt.figure(figsize=(10.5, height))
    y = np.arange(len(names))
    colors = ["#2f6f73" if not name.startswith("moment") else "#7a5195" for name in names]
    plt.barh(y, scores, color=colors)
    plt.yticks(y, names, fontsize=8)
    plt.xlabel(xlabel)
    plt.title(title)
    plt.grid(axis="x", alpha=0.25)
    plt.tight_layout()
    plt.savefig(out_path, dpi=dpi)
    plt.close()


def _plot_group_importance(importance: FeatureImportance, out_path: str, dpi: int) -> None:
    group_scores: Dict[str, float] = {}
    for name, score in zip(importance.names, importance.scores):
        group = _feature_group_name(name)
        group_scores[group] = group_scores.get(group, 0.0) + float(score)
    items = sorted(group_scores.items(), key=lambda x: x[1], reverse=True)
    names = [x[0] for x in items][::-1]
    scores = np.asarray([x[1] for x in items], dtype=np.float64)[::-1]
    plt.figure(figsize=(8.5, max(4.5, 0.35 * len(names) + 1.3)))
    plt.barh(np.arange(len(names)), scores, color="#4c78a8")
    plt.yticks(np.arange(len(names)), names)
    plt.xlabel("Group summed permutation ΔMSE")
    plt.title("Physical Feature Group Importance")
    plt.grid(axis="x", alpha=0.25)
    plt.tight_layout()
    plt.savefig(out_path, dpi=dpi)
    plt.close()


def save_feature_importance_outputs(bundle: PrivilegedInferenceBundle, out_dir: str, top_k: int, dpi: int) -> None:
    permutation = permutation_importance(bundle, batch_size=int(bundle.config["dataset"].get("batch_size", 16384)))
    grad_x_input = gradient_x_input_importance(bundle)
    weight_gate = bundle.model.input_weight_importance(bundle.feature_names)
    gates = bundle.model.gate_importance(bundle.feature_names)
    importances = {
        "permutation_delta_mse": permutation,
        "gradient_x_input": grad_x_input,
        "gate_times_first_layer_weight": weight_gate,
    }
    _write_importance_csv(importances, gates, os.path.join(out_dir, "privileged_feature_importance.csv"))
    _plot_importance_bar(
        permutation,
        os.path.join(out_dir, "privileged_feature_importance.png"),
        top_k=top_k,
        xlabel="Permutation importance: ΔMSE after feature shuffling",
        title="Internal Stress Detector Feature Importance",
        dpi=dpi,
    )
    _plot_importance_bar(
        gates,
        os.path.join(out_dir, "privileged_feature_gates.png"),
        top_k=top_k,
        xlabel="Learned feature gate value",
        title="Learned Sparse Feature Gates",
        dpi=dpi,
    )
    _plot_group_importance(permutation, os.path.join(out_dir, "privileged_feature_group_importance.png"), dpi=dpi)


def _robust_field_for_plot(field: np.ndarray, vmin: float, vmax: float) -> np.ndarray:
    clean = np.asarray(field, dtype=np.float64)
    clean = np.nan_to_num(clean, nan=0.0, posinf=vmax, neginf=vmin)
    return np.clip(clean, vmin, vmax)


def _make_norm(vmin: float, vmax: float, center_zero: bool) -> Normalize:
    if center_zero and vmin < 0.0 < vmax:
        return TwoSlopeNorm(vmin=vmin, vcenter=0.0, vmax=vmax)
    return Normalize(vmin=vmin, vmax=vmax)


def _plot_field_image(
    ax,
    xx: np.ndarray,
    yy: np.ndarray,
    field: np.ndarray,
    title: str,
    cmap: str,
    vmin: float,
    vmax: float,
    center_zero: bool,
):
    field_plot = _robust_field_for_plot(field, vmin=vmin, vmax=vmax)
    norm = _make_norm(vmin=vmin, vmax=vmax, center_zero=center_zero)
    mesh = ax.pcolormesh(xx, yy, field_plot, shading="auto", cmap=cmap, norm=norm, rasterized=True)
    span = vmax - vmin
    if np.isfinite(span) and span > 0.0:
        levels = np.linspace(vmin, vmax, 9)
        ax.contour(xx, yy, field_plot, levels=levels, colors="k", linewidths=0.25, alpha=0.22)
    ax.set_title(title)
    ax.set_xlabel("x (b)")
    ax.set_ylabel("y (b)")
    ax.set_aspect("equal", adjustable="box")
    ax.grid(alpha=0.18)
    return mesh


def save_feature_importance_outputs_legacy(bundle: PrivilegedInferenceBundle, out_dir: str, top_k: int, dpi: int) -> None:
    importance = bundle.model.input_weight_importance(bundle.feature_names)
    order = np.argsort(importance.scores)[::-1]
    with open(os.path.join(out_dir, "privileged_feature_importance.csv"), "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["feature", "importance"])
        for idx in order:
            writer.writerow([importance.names[int(idx)], float(importance.scores[int(idx)])])

    top = importance.topk(top_k)
    names = top.names[::-1]
    scores = top.scores[::-1]
    height = max(5.0, 0.28 * len(names) + 1.5)
    plt.figure(figsize=(9.5, height))
    y = np.arange(len(names))
    plt.barh(y, scores, color="#2f6f73")
    plt.yticks(y, names, fontsize=8)
    plt.xlabel("Mean absolute first-layer weight")
    plt.title("Internal Stress Detector Feature Importance")
    plt.grid(axis="x", alpha=0.25)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "privileged_feature_importance.png"), dpi=dpi)
    plt.close()


def _has_two_dislocation_schema(raw: Mapping[str, np.ndarray]) -> bool:
    return all(key in raw for key in ["x1", "y1", "x2", "y2", "s1", "s2"]) or (
        "x_geom" in raw and "y_geom" in raw and "s1" in raw and "s2" in raw
    )


def _infer_grid(
    bundle: PrivilegedInferenceBundle,
    x_flat: np.ndarray,
    y_flat: np.ndarray,
    tau_ext_value: float,
    s1_value: float,
    s2_value: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n = x_flat.shape[0]
    positions = np.zeros((n, 2, 2), dtype=np.float32)
    positions[:, 1, 0] = x_flat
    positions[:, 1, 1] = y_flat
    signs = np.stack(
        [
            np.full(n, s1_value, dtype=np.float32),
            np.full(n, s2_value, dtype=np.float32),
        ],
        axis=1,
    )
    inner, s_target, feature_names = compute_environment_features(
        positions=positions,
        signs=signs,
        target_index=0,
        config=bundle.env_config,
    )
    if feature_names != bundle.feature_names:
        # The model relies on stable feature order, so fail loudly if a custom
        # precomputed feature table does not match generated grid descriptors.
        raise ValueError("Grid-generated feature names do not match checkpoint feature names.")
    inner_z = apply_inner_feature_standardization(inner, stats=bundle.feature_stats)
    tau_ext = np.full(n, tau_ext_value, dtype=np.float32)

    preds: List[np.ndarray] = []
    tau_inner: List[np.ndarray] = []
    v_ext: List[np.ndarray] = []
    v_inner: List[np.ndarray] = []
    chunk = 65536
    with torch.no_grad():
        for start in range(0, n, chunk):
            end = min(start + chunk, n)
            xb = torch.from_numpy(inner_z[start:end]).to(bundle.device)
            sb = torch.from_numpy(s_target[start:end].reshape(-1, 1)).to(bundle.device)
            tb = torch.from_numpy(tau_ext[start:end].reshape(-1, 1)).to(bundle.device)
            with torch.cuda.amp.autocast(enabled=bundle.device.type == "cuda"):
                out = bundle.model.forward_with_latents(xb, s_target=sb, tau_ext=tb)
                ext = bundle.model.W_ext * out["signed_tau_ext"]
                inner_contrib = bundle.model.W_inner * out["tau_inner_tilde"]
            preds.append(out["v"].detach().cpu().numpy().reshape(-1))
            tau_inner.append(out["tau_inner_tilde"].detach().cpu().numpy().reshape(-1))
            v_ext.append(ext.detach().cpu().numpy().reshape(-1))
            v_inner.append(inner_contrib.detach().cpu().numpy().reshape(-1))
    return (
        np.concatenate(preds),
        np.concatenate(tau_inner),
        np.concatenate(v_ext),
        np.concatenate(v_inner),
        s_target.astype(np.float32),
    )


def _analytic_two_dislocation_velocity(
    bundle: PrivilegedInferenceBundle,
    x_flat: np.ndarray,
    y_flat: np.ndarray,
    tau_ext_value: float,
    s1_value: float,
    s2_value: float,
) -> np.ndarray:
    raw = bundle.data_raw
    s1 = np.full_like(x_flat, s1_value, dtype=np.float32)
    s2 = np.full_like(x_flat, s2_value, dtype=np.float32)
    s1s2 = s1 * s2
    box_lx = float(raw.get("meta_box_lx", np.array([bundle.env_config.box_lx], dtype=np.float32))[0])
    box_ly = float(raw.get("meta_box_ly", np.array([bundle.env_config.box_ly], dtype=np.float32))[0])
    core_eps = float(raw.get("meta_core_eps", np.array([bundle.env_config.core_radius], dtype=np.float32))[0])
    image_order = int(round(float(raw.get("meta_image_order", np.array([3.0], dtype=np.float32))[0])))
    mobility = float(raw.get("meta_mobility", np.array([1.0], dtype=np.float32))[0])
    burgers = float(raw.get("meta_burgers", np.array([1.0], dtype=np.float32))[0])
    use_sign = bool(float(raw.get("meta_velocity_legacy_flag", np.array([1.0], dtype=np.float32))[0]) > 0.5)
    tau_int = tau_internal(x_flat, y_flat, s1s2=s1s2, core_eps=core_eps)
    tau_img = tau_image(
        x_geom=x_flat,
        y_geom=y_flat,
        s1s2=s1s2,
        box_lx=box_lx,
        box_ly=box_ly,
        image_order=image_order,
        core_eps=core_eps,
    )
    tau_ext = np.full_like(x_flat, tau_ext_value, dtype=np.float32)
    return velocity_linear_mobility(
        tau_ext=tau_ext,
        tau_int_local=tau_int,
        tau_image_field=tau_img,
        mobility=mobility,
        burgers=burgers,
        s1=s1,
        use_dislocation_sign=use_sign,
    ).astype(np.float32)


def _field_limits(*fields: np.ndarray, center_zero: bool = False) -> Tuple[float, float]:
    vals = np.concatenate([np.asarray(field, dtype=np.float64).reshape(-1) for field in fields])
    vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        return (-1.0, 1.0) if center_zero else (0.0, 1.0)
    if center_zero:
        lim = float(np.percentile(np.abs(vals), 98.5))
        if not np.isfinite(lim) or lim <= 0.0:
            lim = float(np.max(np.abs(vals)))
        if not np.isfinite(lim) or lim <= 0.0:
            lim = 1.0
        return -lim, lim
    lo = float(np.percentile(vals, 1.5))
    hi = float(np.percentile(vals, 98.5))
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
        lo, hi = float(np.min(vals)), float(np.max(vals))
    if hi <= lo:
        pad = max(abs(lo) * 0.05, 1.0e-6)
        lo -= pad
        hi += pad
    return lo, hi


def plot_two_dislocation_spatial_fields(
    bundle: PrivilegedInferenceBundle,
    out_dir: str,
    grid_n: int,
    quiver_stride: int,
    dpi: int,
    s1_value: float,
    s2_value: float,
) -> List[str]:
    if not _has_two_dislocation_schema(bundle.data_raw):
        return []

    box_lx = float(bundle.data_raw.get("meta_box_lx", np.array([bundle.env_config.box_lx], dtype=np.float32))[0])
    box_ly = float(bundle.data_raw.get("meta_box_ly", np.array([bundle.env_config.box_ly], dtype=np.float32))[0])
    x = np.linspace(-0.5 * box_lx, 0.5 * box_lx, int(grid_n), dtype=np.float32)
    y = np.linspace(-0.5 * box_ly, 0.5 * box_ly, int(grid_n), dtype=np.float32)
    xx, yy = np.meshgrid(x, y, indexing="xy")
    x_flat = xx.reshape(-1)
    y_flat = yy.reshape(-1)

    tau_values = [
        ("min", float(np.min(bundle.data_raw["tau_ext"]))),
        ("mean", float(np.mean(bundle.data_raw["tau_ext"]))),
        ("max", float(np.max(bundle.data_raw["tau_ext"]))),
    ]
    paths: List[str] = []
    for label, tau_value in tau_values:
        pred, tau_inner, v_ext, v_inner, _ = _infer_grid(
            bundle=bundle,
            x_flat=x_flat,
            y_flat=y_flat,
            tau_ext_value=tau_value,
            s1_value=s1_value,
            s2_value=s2_value,
        )
        true = _analytic_two_dislocation_velocity(
            bundle=bundle,
            x_flat=x_flat,
            y_flat=y_flat,
            tau_ext_value=tau_value,
            s1_value=s1_value,
            s2_value=s2_value,
        )
        pred_f = pred.reshape(grid_n, grid_n)
        true_f = true.reshape(grid_n, grid_n)
        resid_f = pred_f - true_f
        tau_inner_f = tau_inner.reshape(grid_n, grid_n)
        v_ext_f = v_ext.reshape(grid_n, grid_n)
        v_inner_f = v_inner.reshape(grid_n, grid_n)

        vmin, vmax = _field_limits(pred_f, true_f)
        rmin, rmax = _field_limits(resid_f, center_zero=True)
        imin, imax = _field_limits(tau_inner_f, center_zero=True)
        cmin, cmax = _field_limits(v_ext_f, v_inner_f, center_zero=True)

        fig, axs = plt.subplots(2, 3, figsize=(16, 9), constrained_layout=True)
        fields = [
            (pred_f, "Predicted velocity", "coolwarm", vmin, vmax, vmin < 0.0 < vmax),
            (true_f, "Analytic/generated velocity", "coolwarm", vmin, vmax, vmin < 0.0 < vmax),
            (resid_f, "Residual", "RdBu_r", rmin, rmax, True),
            (tau_inner_f, r"Detector $\tilde{\tau}_{inner}$", "RdBu_r", imin, imax, True),
            (v_ext_f, "External contribution", "RdBu_r", cmin, cmax, True),
            (v_inner_f, "Internal contribution", "RdBu_r", cmin, cmax, True),
        ]
        for ax, (field, title, cmap, v_lo, v_hi, center_zero) in zip(axs.reshape(-1), fields):
            m = _plot_field_image(
                ax=ax,
                xx=xx,
                yy=yy,
                field=field,
                title=title,
                cmap=cmap,
                vmin=v_lo,
                vmax=v_hi,
                center_zero=center_zero,
            )
            if title == "Predicted velocity":
                stride = max(2, int(quiver_stride))
                sample = _robust_field_for_plot(field, vmin=v_lo, vmax=v_hi)[::stride, ::stride]
                scale = float(np.percentile(np.abs(sample), 90.0))
                if scale < 1.0e-8:
                    scale = 1.0
                ax.quiver(
                    xx[::stride, ::stride],
                    yy[::stride, ::stride],
                    sample / scale,
                    np.zeros_like(sample),
                    color="white",
                    alpha=0.85,
                    scale=25,
                    width=0.003,
                )
            fig.colorbar(m, ax=ax, fraction=0.046, pad=0.04)

        fig.suptitle(
            rf"Privileged spatial fields: $\tau_{{ext}}={tau_value:.4g}$, "
            rf"$s_{{target}}={s1_value:+.0f}$, $s_{{neighbor}}={s2_value:+.0f}$",
            fontsize=14,
        )
        out_path = os.path.join(out_dir, f"privileged_spatial_fields_{label}.png")
        fig.savefig(out_path, dpi=dpi)
        plt.close(fig)
        paths.append(out_path)
    return paths


def main() -> None:
    args = parse_args()
    os.makedirs(args.run_dir, exist_ok=True)
    configure_matplotlib_fonts(args.font_family)
    checkpoint = args.checkpoint or os.path.join(args.run_dir, "best_model.pt")
    bundle = load_privileged_inference_bundle(
        dataset_path=args.dataset_path,
        checkpoint_path=checkpoint,
        device_name=args.device,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )

    metrics = compute_metrics(bundle)
    metrics_path = save_metrics_json(metrics, args.run_dir)
    predictions_path = write_predictions_csv(bundle, args.run_dir)
    plot_training_curves(parse_train_log(os.path.join(args.run_dir, "train.log")), args.run_dir, dpi=args.plot_dpi)
    plot_prediction_figures(bundle, args.run_dir, dpi=args.plot_dpi)
    cases_path = write_specific_case_comparison(bundle, args.run_dir, n_rows=args.compare_samples)
    save_feature_importance_outputs(bundle, args.run_dir, top_k=args.top_k, dpi=args.plot_dpi)
    spatial_paths = plot_two_dislocation_spatial_fields(
        bundle=bundle,
        out_dir=args.run_dir,
        grid_n=args.field_grid,
        quiver_stride=args.quiver_stride,
        dpi=args.plot_dpi,
        s1_value=args.s1_fixed,
        s2_value=args.s2_fixed,
    )

    print(json.dumps(metrics, indent=2))
    print(f"Saved metrics: {metrics_path}")
    print(f"Saved predictions: {predictions_path}")
    print(f"Saved case comparison: {cases_path}")
    if spatial_paths:
        print("Saved spatial figures:")
        for path in spatial_paths:
            print(f"  {path}")


if __name__ == "__main__":
    main()
