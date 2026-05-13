"""Dataset + split + normalization utilities."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset


FEATURE_KEYS = ["x_geom", "y_geom", "s1", "s2", "tau_ext"]
TARGET_KEY = "v"


@dataclass
class NormalizationStats:
    mean: Dict[str, float]
    std: Dict[str, float]
    normalized_keys: List[str]

    def to_dict(self) -> Dict[str, object]:
        return {
            "mean": self.mean,
            "std": self.std,
            "normalized_keys": self.normalized_keys,
        }

    @staticmethod
    def from_dict(state: Dict[str, object]) -> "NormalizationStats":
        return NormalizationStats(
            mean={k: float(v) for k, v in state["mean"].items()},
            std={k: float(v) for k, v in state["std"].items()},
            normalized_keys=list(state["normalized_keys"]),
        )


class DislocationVelocityDataset(Dataset):
    def __init__(
        self,
        features: np.ndarray,
        target: np.ndarray,
    ) -> None:
        self.features = torch.from_numpy(features).float()
        self.target = torch.from_numpy(target).float().reshape(-1, 1)

    def __len__(self) -> int:
        return self.features.shape[0]

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.features[idx], self.target[idx]


def load_npz(path: str) -> Dict[str, np.ndarray]:
    raw = np.load(path)
    data = {k: raw[k].astype(np.float32) for k in raw.files}

    # Backward compatibility: old datasets may only have tau_int.
    if "tau_int_local" not in data and "tau_int" in data:
        data["tau_int_local"] = data["tau_int"].astype(np.float32)
    if "tau_image" not in data:
        data["tau_image"] = np.zeros_like(data["tau_ext"], dtype=np.float32)
    return data


def split_indices(
    n: int,
    val_ratio: float,
    test_ratio: float,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    if val_ratio <= 0.0 or test_ratio <= 0.0 or val_ratio + test_ratio >= 1.0:
        raise ValueError("Require 0 < val_ratio, test_ratio and val_ratio + test_ratio < 1.")

    rng = np.random.default_rng(seed)
    idx = np.arange(n, dtype=np.int64)
    rng.shuffle(idx)

    n_test = int(n * test_ratio)
    n_val = int(n * val_ratio)
    n_train = n - n_val - n_test

    train_idx = idx[:n_train]
    val_idx = idx[n_train : n_train + n_val]
    test_idx = idx[n_train + n_val :]
    return train_idx, val_idx, test_idx


def compute_normalization_stats(
    data: Dict[str, np.ndarray],
    train_idx: np.ndarray,
    normalize_keys: List[str],
    eps: float = 1e-8,
) -> NormalizationStats:
    mean: Dict[str, float] = {}
    std: Dict[str, float] = {}
    for key in normalize_keys:
        arr = data[key][train_idx]
        m = float(arr.mean())
        s = float(arr.std())
        if s < eps:
            s = 1.0
        mean[key] = m
        std[key] = s
    return NormalizationStats(mean=mean, std=std, normalized_keys=list(normalize_keys))


def build_feature_matrix(
    data: Dict[str, np.ndarray],
    stats: NormalizationStats,
) -> np.ndarray:
    cols: List[np.ndarray] = []
    for key in FEATURE_KEYS:
        arr = data[key].copy()
        if key in stats.normalized_keys:
            arr = (arr - stats.mean[key]) / stats.std[key]
        cols.append(arr.reshape(-1, 1))
    return np.concatenate(cols, axis=1).astype(np.float32)


def build_splits(
    data: Dict[str, np.ndarray],
    val_ratio: float,
    test_ratio: float,
    seed: int,
    normalize_keys: List[str],
) -> Tuple[DislocationVelocityDataset, DislocationVelocityDataset, DislocationVelocityDataset, NormalizationStats]:
    n = data[TARGET_KEY].shape[0]
    train_idx, val_idx, test_idx = split_indices(n=n, val_ratio=val_ratio, test_ratio=test_ratio, seed=seed)
    stats = compute_normalization_stats(data=data, train_idx=train_idx, normalize_keys=normalize_keys)
    x = build_feature_matrix(data=data, stats=stats)
    y = data[TARGET_KEY].astype(np.float32)

    train_set = DislocationVelocityDataset(x[train_idx], y[train_idx])
    val_set = DislocationVelocityDataset(x[val_idx], y[val_idx])
    test_set = DislocationVelocityDataset(x[test_idx], y[test_idx])
    return train_set, val_set, test_set, stats
