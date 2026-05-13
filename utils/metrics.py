"""Metrics used in training/evaluation."""

from __future__ import annotations

import numpy as np


def mse_np(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    err = y_true - y_pred
    return float(np.mean(err * err))


def r2_np(y_true: np.ndarray, y_pred: np.ndarray, eps: float = 1e-12) -> float:
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    mean_true = float(np.mean(y_true))
    ss_tot = float(np.sum((y_true - mean_true) ** 2))
    return 1.0 - ss_res / (ss_tot + eps)

