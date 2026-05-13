"""Deep analysis and plotting for physics-discovery model."""

from __future__ import annotations

import argparse
import os
import re
from dataclasses import dataclass
from typing import Dict, List, Tuple

import matplotlib
import numpy as np
import torch
from torch.utils.data import DataLoader

from data.dataset import NormalizationStats, build_splits, load_npz, split_indices
from models.physics_velocity_model import PhysicsDiscoveryModel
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
class InferenceBundle:
    y_true: np.ndarray
    y_pred: np.ndarray
    data_raw: Dict[str, np.ndarray]
    test_indices: np.ndarray
    model: PhysicsDiscoveryModel
    config: Dict[str, object]
    device: torch.device
    norm_stats: NormalizationStats
    feature_keys: List[str]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze run and export discovery figures.")
    parser.add_argument("--run-dir", type=str, required=True, help="Run directory, e.g. artifacts/runs/base")
    parser.add_argument("--dataset-path", type=str, required=True, help="Dataset npz path.")
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Checkpoint path. Defaults to run-dir/best_model.pt",
    )
    parser.add_argument("--device", type=str, default="cuda", help="cuda or cpu")
    parser.add_argument("--num-workers", type=int, default=0, help="DataLoader workers for inference")
    parser.add_argument("--compare-samples", type=int, default=60, help="Number of representative samples.")
    parser.add_argument("--field-grid", type=int, default=181, help="Grid resolution for contour maps.")
    parser.add_argument("--font-family", type=str, default="Microsoft YaHei", help="Preferred font family.")
    parser.add_argument("--plot-dpi", type=int, default=360, help="DPI for high-quality field figures.")
    parser.add_argument("--quiver-stride", type=int, default=12, help="Sampling stride for quiver arrows.")
    parser.add_argument(
        "--s1-fixed",
        type=float,
        default=1.0,
        help="Fixed sign s1 for control-variable spatial plots.",
    )
    parser.add_argument(
        "--s2-fixed",
        type=float,
        default=1.0,
        help="Fixed sign s2 for control-variable spatial plots.",
    )
    return parser.parse_args()


def _configure_matplotlib_fonts(font_family: str) -> str:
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
    for f in preferred:
        if f and f not in deduped:
            deduped.append(f)

    installed = {f.name for f in font_manager.fontManager.ttflist}
    chosen = next((f for f in deduped if f in installed), "DejaVu Sans")
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["font.sans-serif"] = deduped
    plt.rcParams["axes.unicode_minus"] = False
    return chosen


def parse_train_log(log_path: str) -> Dict[str, List[float]]:
    epochs: List[int] = []
    train_loss: List[float] = []
    val_loss: List[float] = []
    test_loss: List[float] = []
    val_r2: List[float] = []
    test_r2: List[float] = []

    if not os.path.exists(log_path):
        return {
            "epochs": epochs,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "test_loss": test_loss,
            "val_r2": val_r2,
            "test_r2": test_r2,
        }

    with open(log_path, "r", encoding="utf-8") as f:
        for line in f:
            m = LOG_PATTERN.search(line)
            if m is None:
                continue
            epochs.append(int(m.group(1)))
            train_loss.append(float(m.group(2)))
            val_loss.append(float(m.group(3)))
            test_loss.append(float(m.group(4)))
            val_r2.append(float(m.group(5)))
            test_r2.append(float(m.group(6)))
    return {
        "epochs": epochs,
        "train_loss": train_loss,
        "val_loss": val_loss,
        "test_loss": test_loss,
        "val_r2": val_r2,
        "test_r2": test_r2,
    }


def load_checkpoint(path: str):
    if not os.path.exists(path):
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def plot_training_curves(history: Dict[str, List[float]], out_dir: str) -> None:
    if len(history["epochs"]) == 0:
        return
    x = np.array(history["epochs"])

    plt.figure(figsize=(8, 5))
    plt.plot(x, history["train_loss"], label="Train Loss")
    plt.plot(x, history["val_loss"], label="Val Loss")
    plt.plot(x, history["test_loss"], label="Test Loss")
    plt.xlabel("Epoch")
    plt.ylabel("MSE Loss")
    plt.title("Training Curves")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "training_loss.png"), dpi=220)
    plt.close()

    plt.figure(figsize=(8, 5))
    plt.plot(x, history["val_r2"], label="Val R2")
    plt.plot(x, history["test_r2"], label="Test R2")
    plt.xlabel("Epoch")
    plt.ylabel("R2")
    plt.title("R2 Curves")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "training_r2.png"), dpi=220)
    plt.close()


def infer_test_set(
    dataset_path: str,
    ckpt_path: str,
    device_name: str,
    num_workers: int,
) -> InferenceBundle:
    ckpt = load_checkpoint(ckpt_path)
    cfg = ckpt["config"]
    data = load_npz(dataset_path)

    n_total = data["v"].shape[0]
    _, _, test_idx = split_indices(
        n=n_total,
        val_ratio=float(cfg["dataset"]["val_ratio"]),
        test_ratio=float(cfg["dataset"]["test_ratio"]),
        seed=int(cfg["seed"]),
    )
    _, _, test_set, split_norm_stats = build_splits(
        data=data,
        val_ratio=float(cfg["dataset"]["val_ratio"]),
        test_ratio=float(cfg["dataset"]["test_ratio"]),
        seed=int(cfg["seed"]),
        normalize_keys=list(cfg["dataset"]["normalize_keys"]),
    )

    ckpt_norm_state = ckpt.get("norm_stats")
    if ckpt_norm_state is not None:
        norm_stats = NormalizationStats.from_dict(ckpt_norm_state)
    else:
        norm_stats = split_norm_stats

    device = torch.device("cuda" if device_name == "cuda" and torch.cuda.is_available() else "cpu")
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
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    def _build_loader(nw: int) -> DataLoader:
        kwargs = {
            "dataset": test_set,
            "batch_size": int(cfg["dataset"]["batch_size"]),
            "shuffle": False,
            "num_workers": nw,
            "pin_memory": device.type == "cuda",
        }
        if nw > 0:
            kwargs["prefetch_factor"] = 2
            kwargs["persistent_workers"] = True
        return DataLoader(**kwargs)

    y_true = []
    y_pred = []
    try:
        loader = _build_loader(num_workers)
        with torch.no_grad():
            for xb, yb in loader:
                xb = xb.to(device, non_blocking=True)
                pred = model(xb)
                y_true.append(yb.numpy())
                y_pred.append(pred.cpu().numpy())
    except RuntimeError as e:
        if num_workers > 0 and "DataLoader worker" in str(e):
            print("Warning: worker failed, fallback to num_workers=0.")
            y_true = []
            y_pred = []
            loader = _build_loader(0)
            with torch.no_grad():
                for xb, yb in loader:
                    xb = xb.to(device, non_blocking=True)
                    pred = model(xb)
                    y_true.append(yb.numpy())
                    y_pred.append(pred.cpu().numpy())
        else:
            raise

    yt = np.concatenate(y_true, axis=0).reshape(-1)
    yp = np.concatenate(y_pred, axis=0).reshape(-1)
    feature_keys = list(cfg.get("dataset", {}).get("feature_keys", []))
    if len(feature_keys) == 0:
        # Infer from checkpoint model input shape for backward compatibility.
        state_dict = ckpt["model_state_dict"]
        in_dim = None
        for cand in ["subnet_local.0.weight", "subnet_global.0.weight"]:
            if cand in state_dict and state_dict[cand].ndim == 2:
                if cand == "subnet_local.0.weight":
                    # local_dim = 4 + sign_dim
                    sign_dim = int(state_dict[cand].shape[1] - 4)
                    in_dim = 2 + sign_dim  # x,y + sign/tau terms
                else:
                    in_dim = int(state_dict[cand].shape[1] + 1)  # map global sign dims to full feature count
                break
        if in_dim is not None and in_dim <= 4:
            feature_keys = ["x_geom", "y_geom", "s1", "s2"]
        else:
            feature_keys = ["x_geom", "y_geom", "s1", "s2", "tau_ext"]

    return InferenceBundle(
        y_true=yt,
        y_pred=yp,
        data_raw=data,
        test_indices=test_idx,
        model=model,
        config=cfg,
        device=device,
        norm_stats=norm_stats,
        feature_keys=feature_keys,
    )


def plot_prediction_figures(y_true: np.ndarray, y_pred: np.ndarray, out_dir: str) -> None:
    r2 = r2_np(y_true, y_pred)
    mse = float(np.mean((y_true - y_pred) ** 2))

    lo = float(min(y_true.min(), y_pred.min()))
    hi = float(max(y_true.max(), y_pred.max()))

    plt.figure(figsize=(6, 6))
    plt.scatter(y_true, y_pred, s=4, alpha=0.25)
    plt.plot([lo, hi], [lo, hi], "r--", linewidth=1.2)
    plt.xlabel("True Velocity")
    plt.ylabel("Predicted Velocity")
    plt.title(f"Prediction Scatter (R2={r2:.4f}, MSE={mse:.4e})")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "pred_vs_true_scatter.png"), dpi=220)
    plt.close()

    residual = y_pred - y_true
    plt.figure(figsize=(8, 5))
    plt.hist(residual, bins=120, alpha=0.85)
    plt.xlabel("Residual (pred - true)")
    plt.ylabel("Count")
    plt.title("Residual Distribution")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "residual_hist.png"), dpi=220)
    plt.close()


def _stratified_pick_indices(bundle: InferenceBundle, n_pick: int, seed: int = 2026) -> np.ndarray:
    n = bundle.y_true.shape[0]
    if n_pick >= n:
        return np.arange(n, dtype=np.int64)
    raw = bundle.data_raw
    tidx = bundle.test_indices
    xg = raw["x_geom"][tidx]
    yg = raw["y_geom"][tidx]
    r = np.sqrt(xg * xg + yg * yg)
    s1 = raw["s1"][tidx]
    s2 = raw["s2"][tidx]

    q1 = float(np.quantile(r, 0.2))
    q2 = float(np.quantile(r, 0.8))
    bins = np.zeros(n, dtype=np.int64)
    bins[r <= q1] = 0
    bins[(r > q1) & (r < q2)] = 1
    bins[r >= q2] = 2

    sign_cls = np.zeros(n, dtype=np.int64)
    sign_cls[(s1 == 1) & (s2 == 1)] = 0
    sign_cls[(s1 == 1) & (s2 == -1)] = 1
    sign_cls[(s1 == -1) & (s2 == 1)] = 2
    sign_cls[(s1 == -1) & (s2 == -1)] = 3

    rng = np.random.default_rng(seed)
    groups: List[np.ndarray] = []
    for b in [0, 1, 2]:
        for c in [0, 1, 2, 3]:
            ids = np.where((bins == b) & (sign_cls == c))[0]
            if ids.size > 0:
                groups.append(ids)

    picks: List[int] = []
    target_each = max(1, n_pick // max(1, len(groups)))
    for ids in groups:
        k = min(target_each, ids.size)
        chosen = rng.choice(ids, size=k, replace=False)
        picks.extend(chosen.tolist())

    if len(picks) < n_pick:
        remain = np.setdiff1d(np.arange(n, dtype=np.int64), np.array(picks, dtype=np.int64), assume_unique=False)
        k = min(n_pick - len(picks), remain.size)
        if k > 0:
            extra = rng.choice(remain, size=k, replace=False)
            picks.extend(extra.tolist())
    return np.array(sorted(picks[:n_pick]), dtype=np.int64)


def write_specific_case_comparison(bundle: InferenceBundle, out_dir: str, n_pick: int) -> str:
    idx_pick = _stratified_pick_indices(bundle, n_pick=n_pick)
    raw = bundle.data_raw
    tidx = bundle.test_indices
    out_path = os.path.join(out_dir, "specific_case_comparison.txt")

    with open(out_path, "w", encoding="utf-8") as f:
        f.write(
            "local_id global_id s1 s2 x_geom y_geom r tau_ext tau_int_local tau_image "
            "v_pred v_true rel_err_percent\n"
        )
        for i in idx_pick:
            g = int(tidx[i])
            xg = float(raw["x_geom"][g])
            yg = float(raw["y_geom"][g])
            r = float(np.sqrt(xg * xg + yg * yg))
            vp = float(bundle.y_pred[i])
            vt = float(bundle.y_true[i])
            denom = max(abs(vt), 1e-8)
            rel = abs(vp - vt) / denom * 100.0
            f.write(
                f"{i:7d} {g:8d} {int(raw['s1'][g]):+2d} {int(raw['s2'][g]):+2d} "
                f"{xg: .6e} {yg: .6e} {r: .6e} {float(raw['tau_ext'][g]): .6e} "
                f"{float(raw['tau_int_local'][g]): .6e} {float(raw['tau_image'][g]): .6e} "
                f"{vp: .6e} {vt: .6e} {rel: .6f}\n"
            )
    return out_path


def _normalize_feature(feature: np.ndarray, key: str, stats: NormalizationStats) -> np.ndarray:
    out = feature.astype(np.float32, copy=False)
    if key in stats.normalized_keys:
        mean = float(stats.mean.get(key, 0.0))
        std = float(stats.std.get(key, 1.0))
        if abs(std) < 1e-8:
            std = 1.0
        out = (out - mean) / std
    return out.astype(np.float32, copy=False)


def _build_grid_inputs(
    bundle: InferenceBundle,
    grid_n: int,
    tau_ext_value: float,
    s1_value: float = 1.0,
    s2_value: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    data = bundle.data_raw
    box_lx = float(data.get("meta_box_lx", np.array([256.0], dtype=np.float32))[0])
    box_ly = float(data.get("meta_box_ly", np.array([256.0], dtype=np.float32))[0])
    x = np.linspace(-0.5 * box_lx, 0.5 * box_lx, grid_n, dtype=np.float32)
    y = np.linspace(-0.5 * box_ly, 0.5 * box_ly, grid_n, dtype=np.float32)
    xx, yy = np.meshgrid(x, y, indexing="xy")

    x_raw = xx.reshape(-1).astype(np.float32)
    y_raw = yy.reshape(-1).astype(np.float32)
    s1_raw = np.full(xx.size, s1_value, dtype=np.float32)
    s2_raw = np.full(xx.size, s2_value, dtype=np.float32)
    tau_ext_raw = np.full(xx.size, tau_ext_value, dtype=np.float32)

    raw_map = {
        "x_geom": x_raw,
        "y_geom": y_raw,
        "s1": s1_raw,
        "s2": s2_raw,
        "tau_ext": tau_ext_raw,
    }
    x_cols: List[np.ndarray] = []
    for key in bundle.feature_keys:
        if key not in raw_map:
            raise KeyError(f"Unsupported feature key for grid generation: {key}")
        x_cols.append(_normalize_feature(raw_map[key], key, bundle.norm_stats))
    x_model = np.stack(x_cols, axis=1).astype(np.float32)
    return xx, yy, x_model, x_raw, y_raw


def _compute_analytic_velocity(
    bundle: InferenceBundle,
    x_raw: np.ndarray,
    y_raw: np.ndarray,
    tau_ext_value: float,
    s1_value: float,
    s2_value: float,
) -> np.ndarray:
    data = bundle.data_raw
    s1_arr = np.full_like(x_raw, s1_value, dtype=np.float32)
    s2_arr = np.full_like(x_raw, s2_value, dtype=np.float32)
    s1s2 = s1_arr * s2_arr

    box_lx = float(data.get("meta_box_lx", np.array([256.0], dtype=np.float32))[0])
    box_ly = float(data.get("meta_box_ly", np.array([256.0], dtype=np.float32))[0])
    core_eps = float(data.get("meta_core_eps", np.array([1e-3], dtype=np.float32))[0])
    image_order = int(round(float(data.get("meta_image_order", np.array([3.0], dtype=np.float32))[0])))
    mobility = float(data.get("meta_mobility", np.array([1.0], dtype=np.float32))[0])
    burgers = float(data.get("meta_burgers", np.array([1.0], dtype=np.float32))[0])
    use_legacy = bool(float(data.get("meta_velocity_legacy_flag", np.array([0.0], dtype=np.float32))[0]) > 0.5)

    tau_int_local = tau_internal(x_raw, y_raw, s1s2=s1s2, core_eps=core_eps)
    tau_img = tau_image(
        x_raw,
        y_raw,
        s1s2=s1s2,
        box_lx=box_lx,
        box_ly=box_ly,
        image_order=image_order,
        core_eps=core_eps,
    )
    tau_ext = np.full_like(x_raw, tau_ext_value, dtype=np.float32)
    v_true = velocity_linear_mobility(
        tau_ext=tau_ext,
        tau_int_local=tau_int_local,
        tau_image_field=tau_img,
        mobility=mobility,
        burgers=burgers,
        s1=s1_arr,
        use_dislocation_sign=use_legacy,
    )
    return v_true.astype(np.float32, copy=False)


def _robust_limits(a: np.ndarray, b: np.ndarray) -> Tuple[float, float]:
    vals = np.concatenate([a.reshape(-1), b.reshape(-1)])
    lo = float(np.percentile(vals, 1.0))
    hi = float(np.percentile(vals, 99.0))
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
        lo = float(np.min(vals))
        hi = float(np.max(vals))
    if hi <= lo:
        hi = lo + 1e-6
    return lo, hi


def _draw_velocity_panel(
    ax,
    xx: np.ndarray,
    yy: np.ndarray,
    field: np.ndarray,
    title: str,
    vmin: float,
    vmax: float,
    quiver_stride: int,
):
    levels = np.linspace(vmin, vmax, 181)
    m = ax.contourf(xx, yy, field, levels=levels, cmap="coolwarm", extend="both")
    ax.contour(xx, yy, field, levels=12, colors="k", linewidths=0.4, alpha=0.25)

    stride = max(2, int(quiver_stride))
    xq = xx[::stride, ::stride]
    yq = yy[::stride, ::stride]
    uq = field[::stride, ::stride]
    uq_ref = float(np.percentile(np.abs(uq), 90.0))
    if uq_ref < 1e-8:
        uq_ref = 1.0
    uq_norm = uq / uq_ref

    ax.quiver(
        xq,
        yq,
        uq_norm,
        np.zeros_like(uq_norm),
        color="white",
        alpha=0.85,
        scale=25,
        width=0.003,
        headwidth=3.5,
        headlength=4.2,
        headaxislength=3.8,
    )
    ax.set_title(title)
    ax.set_xlabel("x (b) / x方向")
    ax.set_ylabel("y (b) / y方向")
    ax.set_aspect("equal", adjustable="box")
    ax.grid(alpha=0.18, linewidth=0.5)
    return m


def plot_latent_fields(bundle: InferenceBundle, out_dir: str, grid_n: int, dpi: int) -> str:
    tau_ext_mean = float(np.mean(bundle.data_raw["tau_ext"]))
    xx, yy, x_grid, _, _ = _build_grid_inputs(
        bundle=bundle,
        grid_n=grid_n,
        tau_ext_value=tau_ext_mean,
        s1_value=1.0,
        s2_value=1.0,
    )
    xb = torch.from_numpy(x_grid).to(bundle.device)
    with torch.no_grad():
        out = bundle.model.forward_with_latents(xb)
        tau_int = out["tau_int_tilde"].detach().cpu().numpy().reshape(grid_n, grid_n)
        tau_img = out["tau_image_tilde"].detach().cpu().numpy().reshape(grid_n, grid_n)

    fig, axs = plt.subplots(1, 2, figsize=(13.5, 5.6), constrained_layout=True)
    m0 = axs[0].contourf(xx, yy, tau_int, levels=160, cmap="RdBu_r")
    axs[0].set_title(r"Learned $\tilde{\tau}_{int}$ / 自学习内部应力")
    axs[0].set_xlabel("x (b)")
    axs[0].set_ylabel("y (b)")
    axs[0].set_aspect("equal", adjustable="box")
    fig.colorbar(m0, ax=axs[0], fraction=0.046, pad=0.04)

    m1 = axs[1].contourf(xx, yy, tau_img, levels=160, cmap="viridis")
    axs[1].set_title(r"Learned $\tilde{\tau}_{image}$ / 自学习镜像应力")
    axs[1].set_xlabel("x (b)")
    axs[1].set_ylabel("y (b)")
    axs[1].set_aspect("equal", adjustable="box")
    fig.colorbar(m1, ax=axs[1], fraction=0.046, pad=0.04)

    out_path = os.path.join(out_dir, "latent_fields_discovery.png")
    plt.savefig(out_path, dpi=dpi)
    plt.close(fig)
    return out_path


def plot_spatial_velocity_comparisons(
    bundle: InferenceBundle,
    out_dir: str,
    grid_n: int,
    quiver_stride: int,
    dpi: int,
    s1_value: float,
    s2_value: float,
) -> Tuple[List[str], str, str]:

    tau_ext_all = bundle.data_raw["tau_ext"].astype(np.float64)
    cases = [
        ("min", "Minimum", "最低", float(np.min(tau_ext_all))),
        ("mean", "Mean", "平均", float(np.mean(tau_ext_all))),
        ("max", "Maximum", "最高", float(np.max(tau_ext_all))),
    ]

    records: List[Dict[str, object]] = []
    for key, en_name, zh_name, tau_ext_value in cases:
        xx, yy, x_model, x_raw, y_raw = _build_grid_inputs(
            bundle=bundle,
            grid_n=grid_n,
            tau_ext_value=tau_ext_value,
            s1_value=s1_value,
            s2_value=s2_value,
        )

        xb = torch.from_numpy(x_model).to(bundle.device)
        with torch.no_grad():
            v_pred_flat = bundle.model(xb).detach().cpu().numpy().reshape(-1)

        v_true_flat = _compute_analytic_velocity(
            bundle=bundle,
            x_raw=x_raw,
            y_raw=y_raw,
            tau_ext_value=tau_ext_value,
            s1_value=s1_value,
            s2_value=s2_value,
        )
        v_pred = v_pred_flat.reshape(grid_n, grid_n)
        v_true = v_true_flat.reshape(grid_n, grid_n)
        mse = float(np.mean((v_pred - v_true) ** 2))
        mae = float(np.mean(np.abs(v_pred - v_true)))
        r2 = float(r2_np(v_true.reshape(-1), v_pred.reshape(-1)))
        records.append(
            {
                "key": key,
                "en_name": en_name,
                "zh_name": zh_name,
                "tau_ext": tau_ext_value,
                "v_true": v_true,
                "v_pred": v_pred,
                "mse": mse,
                "mae": mae,
                "r2": r2,
            }
        )

    single_paths: List[str] = []
    for rec in records:
        v_true = rec["v_true"]
        v_pred = rec["v_pred"]
        vmin, vmax = _robust_limits(v_true, v_pred)

        fig, axs = plt.subplots(1, 2, figsize=(14.2, 6.2), constrained_layout=True)
        _draw_velocity_panel(
            axs[0],
            xx,
            yy,
            v_true,
            title="Analytical Velocity / 解析速度场",
            vmin=vmin,
            vmax=vmax,
            quiver_stride=quiver_stride,
        )
        m = _draw_velocity_panel(
            axs[1],
            xx,
            yy,
            v_pred,
            title="Model Prediction / 网络预测速度场",
            vmin=vmin,
            vmax=vmax,
            quiver_stride=quiver_stride,
        )
        cb = fig.colorbar(m, ax=axs, fraction=0.028, pad=0.02)
        cb.set_label("Velocity v / 速度")
        axs[1].text(
            0.02,
            0.98,
            f"R2={rec['r2']:.4f}\nMSE={rec['mse']:.4e}\nMAE={rec['mae']:.4e}\nquiver: normalized by p90(|v|)",
            transform=axs[1].transAxes,
            ha="left",
            va="top",
            fontsize=9,
            bbox={"facecolor": "white", "alpha": 0.75, "edgecolor": "none"},
        )
        fig.suptitle(
            f"{rec['en_name']} External Load / {rec['zh_name']}外载: "
            f"tau_ext={rec['tau_ext']:.4e}, s1={s1_value:+.0f}, s2={s2_value:+.0f}"
        )

        out_path = os.path.join(out_dir, f"spatial_velocity_contour_{rec['key']}_tau_ext.png")
        fig.savefig(out_path, dpi=dpi)
        plt.close(fig)
        single_paths.append(out_path)

    all_true = np.concatenate([rec["v_true"].reshape(-1) for rec in records], axis=0)
    all_pred = np.concatenate([rec["v_pred"].reshape(-1) for rec in records], axis=0)
    vmin_all, vmax_all = _robust_limits(all_true, all_pred)

    fig, axs = plt.subplots(3, 2, figsize=(14.2, 16.8), constrained_layout=True)
    for i, rec in enumerate(records):
        _draw_velocity_panel(
            axs[i, 0],
            xx,
            yy,
            rec["v_true"],
            title=f"{rec['en_name']} tau_ext: Analytical",
            vmin=vmin_all,
            vmax=vmax_all,
            quiver_stride=quiver_stride,
        )
        m = _draw_velocity_panel(
            axs[i, 1],
            xx,
            yy,
            rec["v_pred"],
            title=f"{rec['en_name']} tau_ext: Prediction",
            vmin=vmin_all,
            vmax=vmax_all,
            quiver_stride=quiver_stride,
        )
        axs[i, 1].text(
            0.02,
            0.98,
            f"tau_ext={rec['tau_ext']:.4e}\nR2={rec['r2']:.4f}\nMSE={rec['mse']:.4e}",
            transform=axs[i, 1].transAxes,
            ha="left",
            va="top",
            fontsize=9,
            bbox={"facecolor": "white", "alpha": 0.75, "edgecolor": "none"},
        )

    cb = fig.colorbar(m, ax=axs, fraction=0.018, pad=0.015)
    cb.set_label("Velocity v / 速度")
    fig.suptitle(
        "Spatial Velocity Contour + Quiver (min / mean / max external load)\n"
        f"控制变量: fixed s1={s1_value:+.0f}, s2={s2_value:+.0f}, vary tau_ext",
        fontsize=13,
    )
    combined_path = os.path.join(out_dir, "spatial_velocity_contour_three_cases.png")
    fig.savefig(combined_path, dpi=dpi)
    plt.close(fig)

    summary_path = os.path.join(out_dir, "spatial_velocity_case_metrics.txt")
    pred_baseline = records[0]["v_pred"]
    pred_delta = 0.0
    for rec in records[1:]:
        pred_delta = max(pred_delta, float(np.max(np.abs(rec["v_pred"] - pred_baseline))))

    with open(summary_path, "w", encoding="utf-8") as f:
        f.write("case tau_ext mse mae r2\n")
        for rec in records:
            f.write(
                f"{rec['key']:>4s} {rec['tau_ext']: .6e} {rec['mse']: .6e} "
                f"{rec['mae']: .6e} {rec['r2']: .6f}\n"
            )
        f.write("\n")
        f.write(f"fixed_s1={s1_value:+.0f}, fixed_s2={s2_value:+.0f}\n")
        f.write(f"max_prediction_delta_between_tau_cases={pred_delta:.6e}\n")
        if pred_delta < 1e-12:
            f.write(
                "Note: current model input does not include tau_ext, so predicted spatial maps "
                "are identical across min/mean/max external load cases.\n"
            )

    return single_paths, combined_path, summary_path


def main() -> None:
    args = parse_args()
    os.makedirs(args.run_dir, exist_ok=True)
    fig_dir = os.path.join(args.run_dir, "figures")
    os.makedirs(fig_dir, exist_ok=True)

    chosen_font = _configure_matplotlib_fonts(args.font_family)

    history = parse_train_log(os.path.join(args.run_dir, "train.log"))
    plot_training_curves(history, fig_dir)

    ckpt_path = args.checkpoint or os.path.join(args.run_dir, "best_model.pt")
    bundle = infer_test_set(
        dataset_path=args.dataset_path,
        ckpt_path=ckpt_path,
        device_name=args.device,
        num_workers=args.num_workers,
    )

    plot_prediction_figures(bundle.y_true, bundle.y_pred, fig_dir)
    cmp_txt = write_specific_case_comparison(bundle, fig_dir, n_pick=args.compare_samples)
    latent_png = plot_latent_fields(bundle, fig_dir, grid_n=args.field_grid, dpi=args.plot_dpi)
    single_paths, combined_path, spatial_summary = plot_spatial_velocity_comparisons(
        bundle=bundle,
        out_dir=fig_dir,
        grid_n=args.field_grid,
        quiver_stride=args.quiver_stride,
        dpi=args.plot_dpi,
        s1_value=float(args.s1_fixed),
        s2_value=float(args.s2_fixed),
    )

    print(f"Selected font: {chosen_font}")
    print("Saved figures:")
    print(os.path.join(fig_dir, "training_loss.png"))
    print(os.path.join(fig_dir, "training_r2.png"))
    print(os.path.join(fig_dir, "pred_vs_true_scatter.png"))
    print(os.path.join(fig_dir, "residual_hist.png"))
    print(latent_png)
    for path in single_paths:
        print(path)
    print(combined_path)
    print("Saved detailed comparison:")
    print(cmp_txt)
    print("Saved spatial metrics:")
    print(spatial_summary)


if __name__ == "__main__":
    main()
