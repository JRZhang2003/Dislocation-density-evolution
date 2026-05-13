"""Environment feature engineering for 2D DDD velocity learning.

The features in this module deliberately avoid the analytic stress kernel.
They summarize the dislocation environment around a target core using signed
spatial moments and regularized near-neighbor singular coordinates.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Mapping, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset


@dataclass(frozen=True)
class EnvironmentFeatureConfig:
    """Configuration for target-centered DDD environment descriptors."""

    box_lx: float = 256.0
    box_ly: float = 256.0
    max_moment_order: int = 3
    k_nearest: int = 8
    core_radius: float = 1.0e-3
    signed_short_range: bool = True
    short_range_mode: str = "singular"
    primitive_coordinate_scale: str = "raw"
    primitive_r2_transform: str = "raw"
    chunk_size: int = 8192

    def to_dict(self) -> Dict[str, object]:
        return {
            "box_lx": self.box_lx,
            "box_ly": self.box_ly,
            "max_moment_order": self.max_moment_order,
            "k_nearest": self.k_nearest,
            "core_radius": self.core_radius,
            "signed_short_range": self.signed_short_range,
            "short_range_mode": self.short_range_mode,
            "primitive_coordinate_scale": self.primitive_coordinate_scale,
            "primitive_r2_transform": self.primitive_r2_transform,
            "chunk_size": self.chunk_size,
        }

    @staticmethod
    def from_dict(state: Mapping[str, object]) -> "EnvironmentFeatureConfig":
        return EnvironmentFeatureConfig(
            box_lx=float(state.get("box_lx", 256.0)),
            box_ly=float(state.get("box_ly", 256.0)),
            max_moment_order=int(state.get("max_moment_order", 3)),
            k_nearest=int(state.get("k_nearest", 8)),
            core_radius=float(state.get("core_radius", 1.0e-3)),
            signed_short_range=bool(state.get("signed_short_range", True)),
            short_range_mode=str(state.get("short_range_mode", "singular")),
            primitive_coordinate_scale=str(state.get("primitive_coordinate_scale", "raw")),
            primitive_r2_transform=str(state.get("primitive_r2_transform", "raw")),
            chunk_size=int(state.get("chunk_size", 8192)),
        )


@dataclass
class InnerFeatureStandardization:
    """Z-score statistics for internal-environment features only."""

    mean: np.ndarray
    std: np.ndarray
    feature_names: List[str]

    def to_dict(self) -> Dict[str, object]:
        return {
            "mean": self.mean.astype(np.float64).tolist(),
            "std": self.std.astype(np.float64).tolist(),
            "feature_names": list(self.feature_names),
        }

    @staticmethod
    def from_dict(state: Mapping[str, object]) -> "InnerFeatureStandardization":
        return InnerFeatureStandardization(
            mean=np.asarray(state["mean"], dtype=np.float32),
            std=np.asarray(state["std"], dtype=np.float32),
            feature_names=[str(x) for x in state["feature_names"]],
        )


class DislocationEnvironmentDataset(Dataset):
    """PyTorch dataset for the privileged-skip velocity model.

    Each item is ``({"inner_features", "s_target", "tau_ext"}, v)``.  The
    external stress is intentionally kept outside the standardized internal
    feature matrix so the model can use it through the explicit physics skip.
    """

    def __init__(
        self,
        inner_features: np.ndarray,
        s_target: np.ndarray,
        tau_ext: np.ndarray,
        target: np.ndarray,
    ) -> None:
        self.inner_features = torch.as_tensor(inner_features, dtype=torch.float32)
        self.s_target = torch.as_tensor(s_target, dtype=torch.float32).reshape(-1, 1)
        self.tau_ext = torch.as_tensor(tau_ext, dtype=torch.float32).reshape(-1, 1)
        self.target = torch.as_tensor(target, dtype=torch.float32).reshape(-1, 1)

        n = self.target.shape[0]
        if self.inner_features.shape[0] != n or self.s_target.shape[0] != n or self.tau_ext.shape[0] != n:
            raise ValueError("All dataset arrays must have the same first dimension.")

    def __len__(self) -> int:
        return int(self.target.shape[0])

    def __getitem__(self, idx: int) -> Tuple[Dict[str, torch.Tensor], torch.Tensor]:
        return (
            {
                "inner_features": self.inner_features[idx],
                "s_target": self.s_target[idx],
                "tau_ext": self.tau_ext[idx],
            },
            self.target[idx],
        )


def minimum_image(delta: np.ndarray, box_length: float) -> np.ndarray:
    """Apply the minimum-image convention to one periodic coordinate."""

    return delta - float(box_length) * np.round(delta / float(box_length))


def moment_powers(max_order: int) -> List[Tuple[int, int]]:
    """Return powers ordered as 1, dx, dy, dx^2, dxdy, dy^2, ..."""

    if max_order < 0:
        raise ValueError("max_moment_order must be non-negative.")
    powers: List[Tuple[int, int]] = []
    for degree in range(max_order + 1):
        for px in range(degree, -1, -1):
            py = degree - px
            powers.append((px, py))
    return powers


def _moment_feature_name(px: int, py: int) -> str:
    degree = px + py
    if degree == 0:
        return "moment_0_sum_s"
    if px == 1 and py == 0:
        return "moment_1_sum_s_dx"
    if px == 0 and py == 1:
        return "moment_1_sum_s_dy"
    pieces = []
    if px > 0:
        pieces.append("dx" if px == 1 else f"dx{px}")
    if py > 0:
        pieces.append("dy" if py == 1 else f"dy{py}")
    return f"moment_{degree}_sum_s_{'_'.join(pieces)}"


def build_environment_feature_names(config: EnvironmentFeatureConfig) -> List[str]:
    """Build stable names for all internal-environment descriptors."""

    names = [_moment_feature_name(px, py) for px, py in moment_powers(config.max_moment_order)]
    mode = str(config.short_range_mode).lower()
    if mode not in {"singular", "primitive", "both"}:
        raise ValueError("short_range_mode must be singular|primitive|both.")
    short_prefix = "signed_nn" if config.signed_short_range else "nn"
    for rank in range(1, config.k_nearest + 1):
        if mode in {"singular", "both"}:
            names.extend(
                [
                    f"{short_prefix}{rank}_inv_r2a",
                    f"{short_prefix}{rank}_dx_inv_r2a",
                    f"{short_prefix}{rank}_dy_inv_r2a",
                ]
            )
        if mode in {"primitive", "both"}:
            names.extend(
                [
                    f"nn{rank}_s",
                    f"nn{rank}_dx",
                    f"nn{rank}_dy",
                    f"nn{rank}_r2",
                ]
            )
    return names


def _primitive_neighbor_values(
    dx: np.ndarray,
    dy: np.ndarray,
    r2: np.ndarray,
    config: EnvironmentFeatureConfig,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    scale_mode = str(config.primitive_coordinate_scale).lower()
    r2_mode = str(config.primitive_r2_transform).lower()
    if scale_mode == "raw":
        dx_out = dx
        dy_out = dy
    elif scale_mode == "box":
        dx_out = dx / float(config.box_lx)
        dy_out = dy / float(config.box_ly)
    else:
        raise ValueError("primitive_coordinate_scale must be raw|box.")

    if r2_mode == "raw":
        r2_out = r2
    elif r2_mode == "box":
        r2_out = dx_out * dx_out + dy_out * dy_out
    elif r2_mode == "log_core":
        core2 = max(float(config.core_radius) * float(config.core_radius), 1.0e-30)
        r2_out = np.log1p(r2 / core2)
    elif r2_mode == "log_box":
        r2_scaled = dx_out * dx_out + dy_out * dy_out
        eps = max((float(config.core_radius) / max(float(config.box_lx), float(config.box_ly))) ** 2, 1.0e-30)
        r2_out = np.log1p(r2_scaled / eps)
    else:
        raise ValueError("primitive_r2_transform must be raw|box|log_core|log_box.")
    return dx_out, dy_out, r2_out


def _ensure_state_shapes(
    positions: np.ndarray,
    signs: np.ndarray,
    target_index: np.ndarray | int | None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    positions = np.asarray(positions, dtype=np.float64)
    signs = np.asarray(signs, dtype=np.float64)

    if positions.ndim == 2:
        positions = positions[None, :, :]
    if signs.ndim == 1:
        signs = signs[None, :]

    if positions.ndim != 3 or positions.shape[2] != 2:
        raise ValueError("positions must have shape (n_samples, n_dislocations, 2) or (n_dislocations, 2).")
    if signs.ndim != 2:
        raise ValueError("signs must have shape (n_samples, n_dislocations) or (n_dislocations,).")
    if positions.shape[:2] != signs.shape:
        raise ValueError("positions and signs must agree on sample and dislocation dimensions.")

    n_samples = positions.shape[0]
    if target_index is None:
        target = np.zeros(n_samples, dtype=np.int64)
    else:
        target = np.asarray(target_index, dtype=np.int64)
        if target.ndim == 0:
            target = np.full(n_samples, int(target), dtype=np.int64)
        target = target.reshape(-1)
        if target.shape[0] != n_samples:
            raise ValueError("target_index must be scalar or have length n_samples.")

    n_dislocations = positions.shape[1]
    if np.any(target < 0) or np.any(target >= n_dislocations):
        raise ValueError("target_index contains an out-of-range dislocation index.")
    return positions, signs, target


def _compute_environment_feature_chunk(
    positions: np.ndarray,
    signs: np.ndarray,
    target_index: np.ndarray,
    config: EnvironmentFeatureConfig,
) -> Tuple[np.ndarray, np.ndarray]:
    n_samples, n_dislocations, _ = positions.shape
    row = np.arange(n_samples, dtype=np.int64)

    x_target = positions[row, target_index, 0][:, None]
    y_target = positions[row, target_index, 1][:, None]
    dx = minimum_image(positions[:, :, 0] - x_target, config.box_lx)
    dy = minimum_image(positions[:, :, 1] - y_target, config.box_ly)

    env_mask = np.ones((n_samples, n_dislocations), dtype=bool)
    env_mask[row, target_index] = False
    signed_mask = np.where(env_mask, signs, 0.0)

    names = build_environment_feature_names(config)
    features = np.zeros((n_samples, len(names)), dtype=np.float64)
    col = 0

    for px, py in moment_powers(config.max_moment_order):
        term = signed_mask
        if px > 0:
            term = term * np.power(dx, px)
        if py > 0:
            term = term * np.power(dy, py)
        features[:, col] = np.sum(term, axis=1)
        col += 1

    r2 = dx * dx + dy * dy
    r2_masked = np.where(env_mask, r2, np.inf)
    k_eff = min(config.k_nearest, max(0, n_dislocations - 1))
    if k_eff > 0:
        nearest_order = np.argsort(r2_masked, axis=1, kind="mergesort")[:, :k_eff]
        core2 = float(config.core_radius) * float(config.core_radius)
        mode = str(config.short_range_mode).lower()

        for rank in range(config.k_nearest):
            if rank >= k_eff:
                if mode in {"singular", "both"}:
                    col += 3
                if mode in {"primitive", "both"}:
                    col += 4
                continue
            idx = nearest_order[:, rank]
            valid = np.isfinite(r2_masked[row, idx])
            neighbor_sign = np.where(valid, signs[row, idx], 0.0)
            if mode in {"singular", "both"}:
                denom = r2[row, idx] + core2
                inv = np.zeros(n_samples, dtype=np.float64)
                inv[valid] = 1.0 / denom[valid]
                weight = neighbor_sign if config.signed_short_range else np.where(valid, 1.0, 0.0)

                features[:, col] = weight * inv
                features[:, col + 1] = weight * dx[row, idx] * inv
                features[:, col + 2] = weight * dy[row, idx] * inv
                col += 3
            if mode in {"primitive", "both"}:
                dx_prim, dy_prim, r2_prim = _primitive_neighbor_values(
                    dx=dx[row, idx],
                    dy=dy[row, idx],
                    r2=r2[row, idx],
                    config=config,
                )
                features[:, col] = neighbor_sign
                features[:, col + 1] = np.where(valid, dx_prim, 0.0)
                features[:, col + 2] = np.where(valid, dy_prim, 0.0)
                features[:, col + 3] = np.where(valid, r2_prim, 0.0)
                col += 4
    return features.astype(np.float32), signs[row, target_index].astype(np.float32)


def compute_environment_features(
    positions: np.ndarray,
    signs: np.ndarray,
    target_index: np.ndarray | int | None = None,
    config: EnvironmentFeatureConfig | None = None,
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """Compute target-centered internal features and target signs.

    Parameters
    ----------
    positions:
        Array with shape ``(n_samples, n_dislocations, 2)``.
    signs:
        Burgers signs with shape ``(n_samples, n_dislocations)``.
    target_index:
        Target dislocation index for each sample. Defaults to zero.
    config:
        Descriptor configuration.
    """

    cfg = config or EnvironmentFeatureConfig()
    positions, signs, target = _ensure_state_shapes(positions, signs, target_index)
    names = build_environment_feature_names(cfg)
    chunk_size = max(1, int(cfg.chunk_size))

    inner_chunks: List[np.ndarray] = []
    sign_chunks: List[np.ndarray] = []
    for start in range(0, positions.shape[0], chunk_size):
        end = min(start + chunk_size, positions.shape[0])
        feat, s_target = _compute_environment_feature_chunk(
            positions=positions[start:end],
            signs=signs[start:end],
            target_index=target[start:end],
            config=cfg,
        )
        inner_chunks.append(feat)
        sign_chunks.append(s_target)

    return np.concatenate(inner_chunks, axis=0), np.concatenate(sign_chunks, axis=0), names


def load_environment_npz(path: str) -> Dict[str, np.ndarray]:
    """Load an npz file without forcing string metadata to float."""

    raw = np.load(path, allow_pickle=False)
    return {k: raw[k] for k in raw.files}


def _get_first(data: Mapping[str, np.ndarray], keys: Tuple[str, ...]) -> np.ndarray | None:
    for key in keys:
        if key in data:
            return data[key]
    return None


def extract_environment_arrays(
    data: Mapping[str, np.ndarray],
) -> Tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None]:
    """Extract positions, signs and target index from common DDD npz schemas."""

    if "positions" in data:
        positions = np.asarray(data["positions"])
    elif "x1" in data and "y1" in data and "x2" in data and "y2" in data:
        positions = np.stack(
            [
                np.stack([data["x1"], data["y1"]], axis=1),
                np.stack([data["x2"], data["y2"]], axis=1),
            ],
            axis=1,
        )
    else:
        x = _get_first(data, ("x", "xs", "x_positions", "pos_x"))
        y = _get_first(data, ("y", "ys", "y_positions", "pos_y"))
        if x is None or y is None:
            positions = None
        else:
            positions = np.stack([x, y], axis=-1)

    if "signs" in data:
        signs = np.asarray(data["signs"])
    elif "s" in data:
        signs = np.asarray(data["s"])
    elif "s1" in data and "s2" in data:
        signs = np.stack([data["s1"], data["s2"]], axis=1)
    else:
        signs = None

    target_index = _get_first(data, ("target_index", "target_indices", "target_id", "target_ids"))
    return positions, signs, target_index


def build_environment_feature_table(
    data: Mapping[str, np.ndarray],
    config: EnvironmentFeatureConfig,
    target_key: str = "v",
) -> Dict[str, np.ndarray | List[str]]:
    """Build or load model-ready privileged features from raw DDD state data."""

    if "inner_features" in data and "s_target" in data and "tau_ext" in data:
        inner_features = np.asarray(data["inner_features"], dtype=np.float32)
        s_target = np.asarray(data["s_target"], dtype=np.float32).reshape(-1)
        tau_ext = np.asarray(data["tau_ext"], dtype=np.float32).reshape(-1)
        raw_names = data.get("feature_names")
        if raw_names is None:
            feature_names = [f"inner_feature_{i}" for i in range(inner_features.shape[1])]
        else:
            feature_names = [str(x) for x in np.asarray(raw_names).reshape(-1)]
    else:
        positions, signs, target_index = extract_environment_arrays(data)
        if positions is None or signs is None:
            raise KeyError(
                "Could not infer DDD state arrays. Provide either precomputed "
                "inner_features/s_target/tau_ext or raw positions/signs arrays."
            )
        inner_features, s_target, feature_names = compute_environment_features(
            positions=positions,
            signs=signs,
            target_index=target_index,
            config=config,
        )
        tau_ext = np.asarray(data["tau_ext"], dtype=np.float32).reshape(-1)

    if target_key not in data:
        raise KeyError(f"Target key '{target_key}' not found in dataset.")
    target = np.asarray(data[target_key], dtype=np.float32).reshape(-1)

    n = target.shape[0]
    if inner_features.shape[0] != n or s_target.shape[0] != n or tau_ext.shape[0] != n:
        raise ValueError("Feature arrays, tau_ext, s_target and target must have the same length.")

    return {
        "inner_features": inner_features.astype(np.float32),
        "s_target": s_target.astype(np.float32),
        "tau_ext": tau_ext.astype(np.float32),
        "target": target.astype(np.float32),
        "feature_names": feature_names,
    }


def fit_inner_feature_standardization(
    inner_features: np.ndarray,
    train_idx: np.ndarray,
    feature_names: List[str],
    eps: float = 1.0e-8,
) -> InnerFeatureStandardization:
    """Fit z-score normalization on training internal features."""

    train_x = np.asarray(inner_features, dtype=np.float32)[train_idx]
    mean = train_x.mean(axis=0).astype(np.float32)
    std = train_x.std(axis=0).astype(np.float32)
    std = np.where(std < eps, 1.0, std).astype(np.float32)
    return InnerFeatureStandardization(mean=mean, std=std, feature_names=list(feature_names))


def apply_inner_feature_standardization(
    inner_features: np.ndarray,
    stats: InnerFeatureStandardization,
) -> np.ndarray:
    """Apply train-set z-score normalization to internal features."""

    x = np.asarray(inner_features, dtype=np.float32)
    return ((x - stats.mean[None, :]) / stats.std[None, :]).astype(np.float32)
