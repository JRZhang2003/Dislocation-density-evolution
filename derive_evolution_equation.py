"""Derive an explicit sparse evolution equation from a privileged DDD model.

The neural model is useful as a high-accuracy internal stress probe.  This
script distills it into a compact symbolic surrogate:

    dx_i/dt = v_i = c_ext * s_i * tau_ext + sum_m c_m Phi_m(environment_i)

where Phi_m are the engineered multipole and near-field descriptors.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import matplotlib
import numpy as np
import torch

matplotlib.use("Agg", force=True)
import matplotlib.pyplot as plt

from analyze_privileged_results import (
    PrivilegedInferenceBundle,
    load_privileged_inference_bundle,
)
from data.environment_features import (
    DislocationEnvironmentDataset,
    apply_inner_feature_standardization,
    build_environment_feature_table,
)
from utils.metrics import r2_np


@dataclass
class SparseEquation:
    names: List[str]
    coef: np.ndarray
    intercept: float
    alpha: float
    r2: float
    mse: float
    target_name: str


def _parse_float_grid(text: str) -> List[float]:
    return [float(x.strip()) for x in str(text).split(",") if x.strip()]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Distill a privileged DDD model into an explicit evolution equation.")
    parser.add_argument("--run-dir", type=str, default="artifacts/runs/privileged_v1")
    parser.add_argument("--dataset-path", type=str, default="artifacts/datasets/dislocation_velocity_privileged.npz")
    parser.add_argument("--checkpoint", type=str, default="", help="Defaults to run-dir/best_model.pt.")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--batch-size", type=int, default=16384)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--top-k", type=int, default=16, help="Maximum internal descriptors retained by importance.")
    parser.add_argument("--max-samples", type=int, default=80000, help="Max samples for sparse equation fitting.")
    parser.add_argument("--alpha-grid", type=str, default="1e-10,3e-10,1e-9,3e-9,1e-8,3e-8,1e-7,3e-7,1e-6,3e-6,1e-5,3e-5,1e-4")
    parser.add_argument("--ridge-grid", type=str, default="0,1e-12,1e-10,1e-8,1e-6,1e-4,1e-3")
    parser.add_argument("--fit-method", type=str, choices=["lasso", "ridge_screen"], default="ridge_screen")
    parser.add_argument(
        "--distill-target",
        type=str,
        choices=["model", "true"],
        default="model",
        help="model distills the neural predictor; true fits the generated labels directly.",
    )
    parser.add_argument("--min-nonzero", type=int, default=5)
    parser.add_argument("--max-nonzero", type=int, default=64)
    parser.add_argument("--plot-dpi", type=int, default=300)
    parser.add_argument(
        "--symbolic-library",
        type=str,
        choices=["primitive", "geometric", "kernel"],
        default="geometric",
        help=(
            "primitive uses base descriptors and low-order products; geometric adds generic polar/RBF/Fourier terms; "
            "kernel additionally tests analytic-kernel candidates."
        ),
    )
    parser.add_argument("--basis-neighbor-ranks", type=int, default=2, help="Nearest-neighbor ranks used in geometric basis.")
    parser.add_argument("--basis-angular-order", type=int, default=-1, help="Override angular order; default reads model config.")
    parser.add_argument("--basis-rbf-dim", type=int, default=-1, help="Override radial RBF dimension; default reads model config.")
    return parser.parse_args()


def _load_importance_scores(run_dir: str, feature_names: Sequence[str]) -> Dict[str, float]:
    candidates = [
        os.path.join(run_dir, "privileged_feature_importance.csv"),
        os.path.join(run_dir, "feature_importance.csv"),
    ]
    score: Dict[str, float] = {name: 0.0 for name in feature_names}
    for path in candidates:
        if not os.path.exists(path):
            continue
        with open(path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            if reader.fieldnames is None:
                continue
            fields = reader.fieldnames
            if "permutation_delta_mse" in fields:
                key = "permutation_delta_mse"
            elif "importance" in fields:
                key = "importance"
            elif len(fields) >= 2:
                key = fields[1]
            else:
                continue
            for row in reader:
                name = row.get("feature", "")
                if name in score:
                    try:
                        score[name] = float(row[key])
                    except (TypeError, ValueError):
                        pass
        return score
    return score


def _feature_group_name(name: str) -> str:
    if name.startswith("moment_0"):
        return "charge"
    if name.startswith("moment_1"):
        return "dipole"
    if name.startswith("moment_2"):
        return "quadrupole"
    if name.startswith("moment_3"):
        return "octupole"
    if "nn" in name:
        return "near_field"
    return "other"


def _select_feature_names(bundle: PrivilegedInferenceBundle, run_dir: str, top_k: int) -> List[str]:
    scores = _load_importance_scores(run_dir, bundle.feature_names)
    gates = bundle.model.feature_gates().detach().cpu().numpy()
    gate_map = dict(zip(bundle.feature_names, gates))

    ranked = sorted(
        bundle.feature_names,
        key=lambda name: (float(scores.get(name, 0.0)), float(gate_map.get(name, 0.0))),
        reverse=True,
    )
    selected: List[str] = []

    # Keep physically important low-order descriptors even if a sparse model
    # assigns them modest individual importance.
    for name in bundle.feature_names:
        if name in {"moment_0_sum_s", "moment_1_sum_s_dx", "moment_1_sum_s_dy"}:
            selected.append(name)

    for group in ["quadrupole", "octupole", "near_field"]:
        group_ranked = [name for name in ranked if _feature_group_name(name) == group]
        for name in group_ranked[: max(1, top_k // 5)]:
            if name not in selected:
                selected.append(name)

    for name in ranked:
        if len(selected) >= top_k:
            break
        if name not in selected:
            selected.append(name)
    return selected[:top_k]


def _build_feature_table_for_indices(
    bundle: PrivilegedInferenceBundle,
    selected_names: Sequence[str],
    max_samples: int,
    symbolic_library: str,
    basis_neighbor_ranks: int,
    basis_angular_order: int,
    basis_rbf_dim: int,
    seed: int = 2026,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[str]]:
    raw = bundle.data_raw
    table = build_environment_feature_table(
        data=raw,
        config=bundle.env_config,
        target_key=str(bundle.config["dataset"].get("target_key", "v")),
    )
    inner_raw = np.asarray(table["inner_features"], dtype=np.float32)
    feature_to_idx = {name: i for i, name in enumerate(bundle.feature_names)}
    selected_idx = [feature_to_idx[name] for name in selected_names]

    all_idx = bundle.test_indices.copy()
    rng = np.random.default_rng(seed)
    if all_idx.shape[0] > max_samples:
        all_idx = np.sort(rng.choice(all_idx, size=int(max_samples), replace=False))

    signed_tau_ext = np.asarray(table["s_target"], dtype=np.float32)[all_idx] * np.asarray(table["tau_ext"], dtype=np.float32)[all_idx]
    selected_raw = inner_raw[all_idx][:, selected_idx].astype(np.float64)
    columns = [signed_tau_ext.astype(np.float64), *[selected_raw[:, j] for j in range(selected_raw.shape[1])]]
    names = ["signed_tau_ext", *selected_names]

    if symbolic_library == "primitive":
        extra_names, extra_cols = _build_primitive_polynomial_terms(
            inner_raw=inner_raw[all_idx].astype(np.float64),
            feature_names=bundle.feature_names,
            selected_names=selected_names,
        )
        names.extend(extra_names)
        columns.extend(extra_cols)
    elif symbolic_library == "geometric":
        extra_names, extra_cols = _build_geometric_basis_terms(
            bundle=bundle,
            inner_raw=inner_raw[all_idx].astype(np.float64),
            feature_names=bundle.feature_names,
            max_rank=basis_neighbor_ranks,
            angular_order=basis_angular_order,
            rbf_dim=basis_rbf_dim,
        )
        names.extend(extra_names)
        columns.extend(extra_cols)
    elif symbolic_library == "kernel":
        extra_names, extra_cols = _build_derived_physical_terms(
            inner_raw=inner_raw[all_idx].astype(np.float64),
            feature_names=bundle.feature_names,
            selected_names=selected_names,
        )
        names.extend(extra_names)
        columns.extend(extra_cols)
    x = np.column_stack(columns).astype(np.float64)
    y_true = np.asarray(table["target"], dtype=np.float32)[all_idx].astype(np.float64)
    return x, y_true, all_idx, names


def _primitive_neighbor_ranks(feature_names: Sequence[str]) -> List[int]:
    ranks: List[int] = []
    pattern = re.compile(r"nn(\d+)_(s|dx|dy|r2)$")
    for name in feature_names:
        match = pattern.fullmatch(name)
        if match is not None:
            rank = int(match.group(1))
            if rank not in ranks:
                ranks.append(rank)
    return sorted(ranks)


def _build_geometric_basis_terms(
    bundle: PrivilegedInferenceBundle,
    inner_raw: np.ndarray,
    feature_names: Sequence[str],
    max_rank: int,
    angular_order: int,
    rbf_dim: int,
) -> Tuple[List[str], List[np.ndarray]]:
    """Generic polar/RBF/Fourier library from primitive neighbor coordinates.

    This mirrors the geometric inductive bias used by the neural detector, but
    it does not contain the analytic edge-dislocation stress kernel.
    """

    model_cfg = bundle.config.get("model", {})
    if angular_order <= 0:
        angular_order = int(model_cfg.get("angular_order", 4))
    if rbf_dim <= 0:
        rbf_dim = int(model_cfg.get("radial_rbf_dim", 16))
    radial_log_min = float(model_cfg.get("radial_log_min", -12.5))
    radial_log_max = float(model_cfg.get("radial_log_max", -0.7))
    token_eps = float(model_cfg.get("token_eps", 1.0e-12))
    max_rank = int(max(1, max_rank))

    centers = np.linspace(radial_log_min, radial_log_max, int(max(1, rbf_dim)), dtype=np.float64)
    if centers.size > 1:
        width = max(abs(float(centers[1] - centers[0])), 1.0e-6)
    else:
        width = 1.0

    name_to_idx = {name: i for i, name in enumerate(feature_names)}
    ranks = _primitive_neighbor_ranks(feature_names)[:max_rank]
    names: List[str] = []
    cols: List[np.ndarray] = []

    for rank in ranks:
        keys = [f"nn{rank}_s", f"nn{rank}_dx", f"nn{rank}_dy", f"nn{rank}_r2"]
        if any(key not in name_to_idx for key in keys):
            continue
        s = inner_raw[:, name_to_idx[f"nn{rank}_s"]]
        dx = inner_raw[:, name_to_idx[f"nn{rank}_dx"]]
        dy = inner_raw[:, name_to_idx[f"nn{rank}_dy"]]
        valid = np.abs(s) > 0.5
        r2_geom = dx * dx + dy * dy + token_eps
        r = np.sqrt(r2_geom)
        log_r = np.log(r)
        cos_theta = np.divide(dx, r, out=np.zeros_like(dx), where=r > 0.0)
        sin_theta = np.divide(dy, r, out=np.zeros_like(dy), where=r > 0.0)

        angular_terms: List[Tuple[str, np.ndarray]] = []
        cos_m = cos_theta
        sin_m = sin_theta
        for order in range(1, int(angular_order) + 1):
            if order == 1:
                cos_m = cos_theta
                sin_m = sin_theta
            else:
                prev_cos = cos_m
                prev_sin = sin_m
                cos_m = prev_cos * cos_theta - prev_sin * sin_theta
                sin_m = prev_sin * cos_theta + prev_cos * sin_theta
            angular_terms.append((f"cos{order}", cos_m))
            angular_terms.append((f"sin{order}", sin_m))

        # Low-order signed angular terms without radial localization.
        for angular_name, angular_value in angular_terms:
            names.append(f"geo_nn{rank}_{angular_name}")
            cols.append(np.where(valid, angular_value, 0.0))
            names.append(f"geo_nn{rank}_s_{angular_name}")
            cols.append(np.where(valid, s * angular_value, 0.0))

        for center_id, center in enumerate(centers, start=1):
            radial = np.exp(-0.5 * ((log_r - center) / width) ** 2)
            radial = np.where(valid, radial, 0.0)
            names.append(f"geo_nn{rank}_rbf{center_id:02d}")
            cols.append(radial)
            names.append(f"geo_nn{rank}_s_rbf{center_id:02d}")
            cols.append(s * radial)
            for angular_name, angular_value in angular_terms:
                names.append(f"geo_nn{rank}_rbf{center_id:02d}_{angular_name}")
                cols.append(radial * angular_value)
                names.append(f"geo_nn{rank}_s_rbf{center_id:02d}_{angular_name}")
                cols.append(s * radial * angular_value)

    return names, cols


def _build_primitive_polynomial_terms(
    inner_raw: np.ndarray,
    feature_names: Sequence[str],
    selected_names: Sequence[str],
) -> Tuple[List[str], List[np.ndarray]]:
    """Build low-order products from primitive neighbor coordinates only.

    These terms do not inject inverse-distance analytic kernels.  They allow the
    equation distillation step to express simple nonlinear geometry discovered
    from base coordinates.
    """

    name_to_idx = {name: i for i, name in enumerate(feature_names)}
    selected_set = set(selected_names)
    ranks: List[int] = []
    pattern = re.compile(r"nn(\d+)_(s|dx|dy|r2)$")
    for name in feature_names:
        match = pattern.fullmatch(name)
        if match is not None:
            rank = int(match.group(1))
            if rank not in ranks:
                ranks.append(rank)
    names: List[str] = []
    cols: List[np.ndarray] = []

    for rank in sorted(ranks):
        keys = [f"nn{rank}_s", f"nn{rank}_dx", f"nn{rank}_dy", f"nn{rank}_r2"]
        if any(key not in name_to_idx for key in keys):
            continue
        s = inner_raw[:, name_to_idx[f"nn{rank}_s"]]
        dx = inner_raw[:, name_to_idx[f"nn{rank}_dx"]]
        dy = inner_raw[:, name_to_idx[f"nn{rank}_dy"]]
        r2 = inner_raw[:, name_to_idx[f"nn{rank}_r2"]]
        rank_selected = any(key in selected_set for key in keys) or rank <= 2
        if not rank_selected:
            continue
        candidates = [
            (f"nn{rank}_s_dx", s * dx),
            (f"nn{rank}_s_dy", s * dy),
            (f"nn{rank}_s_dx2", s * dx * dx),
            (f"nn{rank}_s_dx_dy", s * dx * dy),
            (f"nn{rank}_s_dy2", s * dy * dy),
            (f"nn{rank}_s_dx3", s * dx * dx * dx),
            (f"nn{rank}_s_dx2_dy", s * dx * dx * dy),
            (f"nn{rank}_s_dx_dy2", s * dx * dy * dy),
            (f"nn{rank}_s_dy3", s * dy * dy * dy),
            (f"nn{rank}_s_r2", s * r2),
        ]
        for name, col in candidates:
            names.append(name)
            cols.append(col)
    return names, cols


def _build_derived_physical_terms(
    inner_raw: np.ndarray,
    feature_names: Sequence[str],
    selected_names: Sequence[str],
) -> Tuple[List[str], List[np.ndarray]]:
    """Construct optional analytic-kernel candidates from near-field descriptors.

    This is intentionally opt-in.  The default primitive library avoids
    injecting the known edge-dislocation stress kernel into the equation search.
    """

    name_to_idx = {name: i for i, name in enumerate(feature_names)}
    ranks: List[int] = []
    pattern = re.compile(r"signed_nn(\d+)_")
    for name in feature_names:
        match = pattern.search(name)
        if match is not None:
            rank = int(match.group(1))
            if rank not in ranks:
                ranks.append(rank)
    ranks = sorted(ranks)
    selected_set = set(selected_names)

    names: List[str] = []
    cols: List[np.ndarray] = []
    edge_terms: List[np.ndarray] = []
    dx_terms: List[np.ndarray] = []
    dy_terms: List[np.ndarray] = []
    inv_terms: List[np.ndarray] = []

    for rank in ranks:
        inv_name = f"signed_nn{rank}_inv_r2a"
        dx_name = f"signed_nn{rank}_dx_inv_r2a"
        dy_name = f"signed_nn{rank}_dy_inv_r2a"
        if inv_name not in name_to_idx or dx_name not in name_to_idx or dy_name not in name_to_idx:
            continue
        inv = inner_raw[:, name_to_idx[inv_name]]
        dx = inner_raw[:, name_to_idx[dx_name]]
        dy = inner_raw[:, name_to_idx[dy_name]]
        denom = dx * dx + dy * dy
        eps = max(float(np.percentile(denom[denom > 0.0], 1.0)) * 1.0e-6 if np.any(denom > 0.0) else 1.0e-12, 1.0e-14)
        edge_kernel = dx * (dx * dx - dy * dy) / (denom + eps)
        mixed_kernel = 2.0 * dx * dx * dy / (denom + eps)

        edge_terms.append(edge_kernel)
        dx_terms.append(dx)
        dy_terms.append(dy)
        inv_terms.append(inv)

        rank_is_selected = inv_name in selected_set or dx_name in selected_set or dy_name in selected_set or rank <= 2
        if rank_is_selected:
            names.extend([f"edge_kernel_nn{rank}", f"mixed_kernel_nn{rank}"])
            cols.extend([edge_kernel, mixed_kernel])

    if edge_terms:
        names.extend(
            [
                "near_sum_edge_kernel",
                "near_sum_dx_inv_r2a",
                "near_sum_dy_inv_r2a",
                "near_sum_inv_r2a",
            ]
        )
        cols.extend(
            [
                np.sum(np.stack(edge_terms, axis=1), axis=1),
                np.sum(np.stack(dx_terms, axis=1), axis=1),
                np.sum(np.stack(dy_terms, axis=1), axis=1),
                np.sum(np.stack(inv_terms, axis=1), axis=1),
            ]
        )
    return names, cols


def _predict_model_for_indices(
    bundle: PrivilegedInferenceBundle,
    indices: np.ndarray,
    batch_size: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    raw = bundle.data_raw
    table = build_environment_feature_table(
        data=raw,
        config=bundle.env_config,
        target_key=str(bundle.config["dataset"].get("target_key", "v")),
    )
    inner_z = apply_inner_feature_standardization(np.asarray(table["inner_features"], dtype=np.float32), bundle.feature_stats)
    s_target = np.asarray(table["s_target"], dtype=np.float32)
    tau_ext = np.asarray(table["tau_ext"], dtype=np.float32)
    target = np.asarray(table["target"], dtype=np.float32)

    pred_chunks: List[np.ndarray] = []
    inner_chunks: List[np.ndarray] = []
    ext_chunks: List[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, len(indices), batch_size):
            idx = indices[start : start + batch_size]
            xb = torch.from_numpy(inner_z[idx]).to(bundle.device)
            sb = torch.from_numpy(s_target[idx].reshape(-1, 1)).to(bundle.device)
            tb = torch.from_numpy(tau_ext[idx].reshape(-1, 1)).to(bundle.device)
            with torch.cuda.amp.autocast(enabled=bundle.device.type == "cuda"):
                out = bundle.model.forward_with_latents(xb, s_target=sb, tau_ext=tb)
                ext = bundle.model.W_ext * out["signed_tau_ext"]
                inner = bundle.model.W_inner * out["tau_inner_tilde"]
            pred_chunks.append(out["v"].detach().cpu().numpy().reshape(-1))
            inner_chunks.append(inner.detach().cpu().numpy().reshape(-1))
            ext_chunks.append(ext.detach().cpu().numpy().reshape(-1))
    return np.concatenate(pred_chunks), np.concatenate(inner_chunks), target[indices].astype(np.float64)


def _standardize_design(x: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    mean = x.mean(axis=0)
    std = x.std(axis=0)
    std[std < 1.0e-12] = 1.0
    return (x - mean[None, :]) / std[None, :], mean, std


def _soft_threshold(z: np.ndarray, thresh: float) -> np.ndarray:
    return np.sign(z) * np.maximum(np.abs(z) - thresh, 0.0)


def _fit_lasso_cd(x: np.ndarray, y: np.ndarray, alpha: float, max_iter: int = 5000, tol: float = 1.0e-8) -> np.ndarray:
    n, p = x.shape
    beta = np.zeros(p, dtype=np.float64)
    x_norm = np.mean(x * x, axis=0)
    residual = y.copy()
    for _ in range(max_iter):
        beta_old = beta.copy()
        for j in range(p):
            residual += x[:, j] * beta[j]
            rho = np.mean(x[:, j] * residual)
            beta[j] = _soft_threshold(np.asarray([rho]), alpha)[0] / max(x_norm[j], 1.0e-12)
            residual -= x[:, j] * beta[j]
        if np.max(np.abs(beta - beta_old)) < tol:
            break
    return beta


def _solve_ridge_standardized(x: np.ndarray, y: np.ndarray, ridge: float) -> np.ndarray:
    if x.shape[1] == 0:
        return np.zeros(0, dtype=np.float64)
    xtx = (x.T @ x) / float(max(1, x.shape[0]))
    xty = (x.T @ y) / float(max(1, x.shape[0]))
    ridge = float(max(ridge, 0.0))
    if ridge > 0.0:
        xtx = xtx.copy()
        diag = np.diag_indices_from(xtx)
        xtx[diag] += ridge
    try:
        return np.linalg.solve(xtx, xty)
    except np.linalg.LinAlgError:
        return np.linalg.pinv(xtx) @ xty


def _fit_ridge_screen(
    x_raw: np.ndarray,
    y: np.ndarray,
    names: Sequence[str],
    ridge_grid: Sequence[float],
    min_nonzero: int,
    max_nonzero: int,
    target_name: str,
    seed: int = 2026,
) -> SparseEquation:
    """Fit a sparse linear surrogate with stable screening plus ridge refits.

    The geometric symbolic library contains many strongly correlated
    log-radial/Fourier terms. Plain coordinate-descent Lasso often selects an
    arbitrary member of such a correlated group and underfits the neural
    internal probe. This routine first ranks candidates by both univariate
    correlation and dense ridge coefficients, then refits compact ridge models
    on the screened terms.
    """

    x, mean, std = _standardize_design(x_raw)
    y_mean = float(y.mean())
    y_center = y - y_mean
    n, p = x.shape
    if p == 0:
        pred = np.full_like(y, y_mean, dtype=np.float64)
        return SparseEquation([], np.zeros(0, dtype=np.float64), y_mean, 0.0, float(r2_np(y, pred)), float(np.mean((pred - y) ** 2)), target_name)

    ridge_values = [float(v) for v in ridge_grid]
    if len(ridge_values) == 0:
        ridge_values = [0.0]

    rng = np.random.default_rng(seed)
    order_rows = rng.permutation(n)
    n_train = max(1, int(0.8 * n))
    train_rows = order_rows[:n_train]
    val_rows = order_rows[n_train:]
    if val_rows.size == 0:
        val_rows = train_rows
    x_train = x[train_rows]
    y_train = y_center[train_rows]
    x_val = x[val_rows]
    y_val = y_center[val_rows]

    corr = np.abs((x_train.T @ y_train) / float(max(1, x_train.shape[0])))
    orders = [np.argsort(corr)[::-1]]
    for ridge in ridge_values:
        beta_all = _solve_ridge_standardized(x_train, y_train, ridge=ridge)
        orders.append(np.argsort(np.abs(beta_all))[::-1])

    k_min = max(1, min(int(min_nonzero), p))
    k_max = max(k_min, min(int(max_nonzero), p))
    best = None
    seen_orders = set()
    for order in orders:
        order_key = tuple(int(i) for i in order[:k_max])
        if order_key in seen_orders:
            continue
        seen_orders.add(order_key)
        for k in range(k_min, k_max + 1):
            active = np.asarray(order[:k], dtype=np.int64)
            x_train_active = x_train[:, active]
            x_val_active = x_val[:, active]
            for ridge in ridge_values:
                beta_active = _solve_ridge_standardized(x_train_active, y_train, ridge=ridge)
                pred_val = x_val_active @ beta_active
                val_mse = float(np.mean((pred_val - y_val) ** 2))
                # Keep the validation error dominant; use a tiny complexity
                # preference only to break near-ties toward shorter equations.
                score = val_mse + 1.0e-10 * float(k)
                cand = (score, val_mse, ridge, active)
                if best is None or cand[0] < best[0]:
                    best = cand

    assert best is not None
    _, _, best_ridge, active = best
    beta_active = _solve_ridge_standardized(x[:, active], y_center, ridge=best_ridge)
    beta_std = np.zeros(p, dtype=np.float64)
    beta_std[active] = beta_active
    coef = beta_std / std
    intercept = y_mean - float(np.dot(mean, coef))
    pred = intercept + x_raw @ coef
    mse = float(np.mean((pred - y) ** 2))
    r2 = float(r2_np(y, pred))
    return SparseEquation(
        names=list(names),
        coef=np.asarray(coef, dtype=np.float64),
        intercept=float(intercept),
        alpha=float(best_ridge),
        r2=float(r2),
        mse=float(mse),
        target_name=target_name,
    )


def _fit_lasso_sparse_equation(
    x_raw: np.ndarray,
    y: np.ndarray,
    names: Sequence[str],
    alpha_grid: Sequence[float],
    min_nonzero: int,
    max_nonzero: int,
    target_name: str,
) -> SparseEquation:
    x, mean, std = _standardize_design(x_raw)
    y_mean = float(y.mean())
    y_center = y - y_mean

    best = None
    for alpha in alpha_grid:
        beta_std = _fit_lasso_cd(x, y_center, alpha=float(alpha))
        coef = beta_std / std
        intercept = y_mean - float(np.dot(mean, coef))
        pred = intercept + x_raw @ coef
        mse = float(np.mean((pred - y) ** 2))
        r2 = float(r2_np(y, pred))
        nnz = int(np.count_nonzero(np.abs(coef) > 1.0e-12))
        complexity_penalty = 5.0e-5 * abs(nnz - min(max(nnz, min_nonzero), max_nonzero))
        if nnz < min_nonzero:
            complexity_penalty += 1.0e-3 * (min_nonzero - nnz)
        if nnz > max_nonzero:
            complexity_penalty += 1.0e-3 * (nnz - max_nonzero)
        score = mse + complexity_penalty
        cand = (score, mse, r2, alpha, coef, intercept, nnz)
        if best is None or cand[0] < best[0]:
            best = cand

    assert best is not None
    _, mse, r2, alpha, coef, intercept, _ = best
    return SparseEquation(
        names=list(names),
        coef=np.asarray(coef, dtype=np.float64),
        intercept=float(intercept),
        alpha=float(alpha),
        r2=float(r2),
        mse=float(mse),
        target_name=target_name,
    )


def _fit_sparse_equation(
    x_raw: np.ndarray,
    y: np.ndarray,
    names: Sequence[str],
    alpha_grid: Sequence[float],
    ridge_grid: Sequence[float],
    min_nonzero: int,
    max_nonzero: int,
    target_name: str,
    fit_method: str,
) -> SparseEquation:
    if str(fit_method).lower() == "lasso":
        return _fit_lasso_sparse_equation(
            x_raw=x_raw,
            y=y,
            names=names,
            alpha_grid=alpha_grid,
            min_nonzero=min_nonzero,
            max_nonzero=max_nonzero,
            target_name=target_name,
        )
    return _fit_ridge_screen(
        x_raw=x_raw,
        y=y,
        names=names,
        ridge_grid=ridge_grid,
        min_nonzero=min_nonzero,
        max_nonzero=max_nonzero,
        target_name=target_name,
    )


def _format_term(coef: float, name: str, precision: int = 6) -> str:
    sign = "+" if coef >= 0.0 else "-"
    return f" {sign} {abs(coef):.{precision}e}*{name}"


def equation_to_text(eq: SparseEquation, threshold: float = 1.0e-12) -> str:
    parts = [f"{eq.target_name} = {eq.intercept:.6e}"]
    order = np.argsort(np.abs(eq.coef))[::-1]
    for idx in order:
        coef = float(eq.coef[idx])
        if abs(coef) <= threshold:
            continue
        parts.append(_format_term(coef, eq.names[idx]))
    return "".join(parts)


def _write_equation_outputs(
    run_dir: str,
    total_eq: SparseEquation,
    inner_eq: SparseEquation,
    selected_names: Sequence[str],
    model_metrics: Dict[str, float],
    symbolic_library: str,
    fit_method: str,
    distill_target: str,
) -> None:
    txt_path = os.path.join(run_dir, "derived_evolution_equation.txt")
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write("Derived sparse DDD evolution equation\n")
        f.write("======================================\n\n")
        f.write("State variable interpretation:\n")
        f.write("  dx_i/dt = v_i\n")
        f.write("  signed_tau_ext = s_i * tau_ext\n")
        f.write("  Phi_m are target-centered multipole / near-field descriptors.\n")
        f.write("  The default geometric library uses polar/RBF/Fourier bases from primitive coordinates.\n")
        f.write("  Analytic edge-dislocation kernels are opt-in only via --symbolic-library kernel.\n\n")
        f.write("Distillation settings:\n")
        f.write(f"  symbolic_library: {symbolic_library}\n")
        f.write(f"  fit_method: {fit_method}\n")
        f.write(f"  distill_target: {distill_target}\n\n")
        f.write("Total velocity equation:\n")
        f.write(equation_to_text(total_eq) + "\n\n")
        f.write(f"Total equation R2={total_eq.r2:.8f}, MSE={total_eq.mse:.8e}, regularization={total_eq.alpha:.3e}\n\n")
        f.write("Internal neural-stress surrogate equation:\n")
        f.write(equation_to_text(inner_eq) + "\n\n")
        f.write(f"Internal equation R2={inner_eq.r2:.8f}, MSE={inner_eq.mse:.8e}, regularization={inner_eq.alpha:.3e}\n\n")
        f.write("Selected internal descriptors:\n")
        for name in selected_names:
            f.write(f"  - {name}\n")
        f.write("\nModel reference metrics:\n")
        for key, value in model_metrics.items():
            if isinstance(value, (float, int, np.floating, np.integer)):
                f.write(f"  {key}: {float(value):.8e}\n")
            else:
                f.write(f"  {key}: {value}\n")

    csv_path = os.path.join(run_dir, "derived_evolution_equation_coefficients.csv")
    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["target", "term", "coefficient"])
        writer.writerow([total_eq.target_name, "intercept", total_eq.intercept])
        for name, coef in zip(total_eq.names, total_eq.coef):
            writer.writerow([total_eq.target_name, name, coef])
        writer.writerow([inner_eq.target_name, "intercept", inner_eq.intercept])
        for name, coef in zip(inner_eq.names, inner_eq.coef):
            writer.writerow([inner_eq.target_name, name, coef])


def _write_equation_python(run_dir: str, eq: SparseEquation) -> None:
    path = os.path.join(run_dir, "derived_evolution_equation.py")
    terms = [(name, float(coef)) for name, coef in zip(eq.names, eq.coef) if abs(float(coef)) > 1.0e-12]
    with open(path, "w", encoding="utf-8") as f:
        f.write('"""Auto-generated sparse DDD velocity equation."""\n\n')
        f.write("def velocity_equation(features):\n")
        f.write('    """Return v_i = dx_i/dt from a dict of feature values."""\n')
        f.write(f"    v = {eq.intercept:.16e}\n")
        for name, coef in terms:
            f.write(f"    v += {coef:.16e} * features[{name!r}]\n")
        f.write("    return v\n")


def _plot_equation_diagnostics(
    run_dir: str,
    y_true: np.ndarray,
    y_model: np.ndarray,
    y_sparse: np.ndarray,
    inner_model: np.ndarray,
    inner_sparse: np.ndarray,
    total_eq: SparseEquation,
    inner_eq: SparseEquation,
    dpi: int,
) -> None:
    lo = float(np.min([y_true.min(), y_model.min(), y_sparse.min()]))
    hi = float(np.max([y_true.max(), y_model.max(), y_sparse.max()]))

    fig, axs = plt.subplots(1, 2, figsize=(12, 5))
    axs[0].scatter(y_true, y_sparse, s=5, alpha=0.28, edgecolors="none", label="Sparse equation")
    axs[0].scatter(y_true, y_model, s=5, alpha=0.18, edgecolors="none", label="Neural model")
    axs[0].plot([lo, hi], [lo, hi], "k--", linewidth=1.0)
    axs[0].set_xlabel("True velocity")
    axs[0].set_ylabel("Predicted velocity")
    axs[0].set_title(f"Total Equation Fit (R2={total_eq.r2:.4f})")
    axs[0].grid(alpha=0.25)
    axs[0].legend()

    lo_i = float(min(inner_model.min(), inner_sparse.min()))
    hi_i = float(max(inner_model.max(), inner_sparse.max()))
    axs[1].scatter(inner_model, inner_sparse, s=5, alpha=0.28, edgecolors="none")
    axs[1].plot([lo_i, hi_i], [lo_i, hi_i], "k--", linewidth=1.0)
    axs[1].set_xlabel("Neural internal contribution")
    axs[1].set_ylabel("Sparse internal equation")
    axs[1].set_title(f"Internal Surrogate Fit (R2={inner_eq.r2:.4f})")
    axs[1].grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(os.path.join(run_dir, "derived_evolution_equation_fit.png"), dpi=dpi)
    plt.close(fig)

    order = np.argsort(np.abs(total_eq.coef))[::-1]
    names = [total_eq.names[i] for i in order if abs(total_eq.coef[i]) > 1.0e-12]
    coef = np.asarray([total_eq.coef[i] for i in order if abs(total_eq.coef[i]) > 1.0e-12])
    names = names[::-1]
    coef = coef[::-1]
    plt.figure(figsize=(10, max(4.5, 0.3 * len(names) + 1.5)))
    colors = ["#2f6f73" if c >= 0 else "#b55a5a" for c in coef]
    plt.barh(np.arange(len(names)), coef, color=colors)
    plt.yticks(np.arange(len(names)), names, fontsize=8)
    plt.axvline(0.0, color="k", linewidth=0.8)
    plt.xlabel("Coefficient in explicit velocity equation")
    plt.title("Derived Evolution Equation Coefficients")
    plt.grid(axis="x", alpha=0.25)
    plt.tight_layout()
    plt.savefig(os.path.join(run_dir, "derived_evolution_equation_coefficients.png"), dpi=dpi)
    plt.close()


def main() -> None:
    args = parse_args()
    checkpoint = args.checkpoint or os.path.join(args.run_dir, "best_model.pt")
    os.makedirs(args.run_dir, exist_ok=True)
    bundle = load_privileged_inference_bundle(
        dataset_path=args.dataset_path,
        checkpoint_path=checkpoint,
        device_name=args.device,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )
    selected = _select_feature_names(bundle, run_dir=args.run_dir, top_k=args.top_k)
    x, y_true, indices, names = _build_feature_table_for_indices(
        bundle=bundle,
        selected_names=selected,
        max_samples=args.max_samples,
        symbolic_library=args.symbolic_library,
        basis_neighbor_ranks=args.basis_neighbor_ranks,
        basis_angular_order=args.basis_angular_order,
        basis_rbf_dim=args.basis_rbf_dim,
    )
    y_model, inner_model, y_true_check = _predict_model_for_indices(bundle, indices=indices, batch_size=args.batch_size)
    if not np.allclose(y_true, y_true_check, rtol=1.0e-5, atol=1.0e-7):
        y_true = y_true_check

    alpha_grid = _parse_float_grid(args.alpha_grid)
    ridge_grid = _parse_float_grid(args.ridge_grid)
    total_target = y_model if args.distill_target == "model" else y_true
    total_eq = _fit_sparse_equation(
        x_raw=x,
        y=total_target,
        names=names,
        alpha_grid=alpha_grid,
        ridge_grid=ridge_grid,
        min_nonzero=args.min_nonzero,
        max_nonzero=args.max_nonzero,
        target_name="v_i",
        fit_method=args.fit_method,
    )
    # Internal equation excludes signed_tau_ext by construction.
    inner_eq = _fit_sparse_equation(
        x_raw=x[:, 1:],
        y=inner_model,
        names=names[1:],
        alpha_grid=alpha_grid,
        ridge_grid=ridge_grid,
        min_nonzero=max(1, args.min_nonzero - 1),
        max_nonzero=max(1, args.max_nonzero - 1),
        target_name="v_inner_i",
        fit_method=args.fit_method,
    )
    y_sparse = total_eq.intercept + x @ total_eq.coef
    inner_sparse = inner_eq.intercept + x[:, 1:] @ inner_eq.coef
    model_metrics = {
        "neural_model_r2_on_fit_samples": float(r2_np(y_true, y_model)),
        "neural_model_mse_on_fit_samples": float(np.mean((y_model - y_true) ** 2)),
        "sparse_total_r2_vs_distill_target": total_eq.r2,
        "sparse_total_mse_vs_distill_target": total_eq.mse,
        "sparse_total_r2_vs_true": float(r2_np(y_true, y_sparse)),
        "sparse_total_mse_vs_true": float(np.mean((y_sparse - y_true) ** 2)),
        "sparse_total_r2_vs_neural_model": float(r2_np(y_model, y_sparse)),
        "sparse_total_mse_vs_neural_model": float(np.mean((y_sparse - y_model) ** 2)),
        "sparse_internal_r2_vs_neural_internal": inner_eq.r2,
        "sparse_internal_mse_vs_neural_internal": inner_eq.mse,
        "symbolic_library": args.symbolic_library,
        "fit_method": args.fit_method,
        "distill_target": args.distill_target,
    }
    _write_equation_outputs(
        args.run_dir,
        total_eq,
        inner_eq,
        selected,
        model_metrics,
        symbolic_library=args.symbolic_library,
        fit_method=args.fit_method,
        distill_target=args.distill_target,
    )
    _write_equation_python(args.run_dir, total_eq)
    _plot_equation_diagnostics(
        run_dir=args.run_dir,
        y_true=y_true,
        y_model=y_model,
        y_sparse=y_sparse,
        inner_model=inner_model,
        inner_sparse=inner_sparse,
        total_eq=total_eq,
        inner_eq=inner_eq,
        dpi=args.plot_dpi,
    )
    print(equation_to_text(total_eq))
    print(json.dumps(model_metrics, indent=2))


if __name__ == "__main__":
    main()
