"""Training losses and evaluation metrics for steering regression."""
from typing import Callable

import torch
from torch.nn import functional as F

HUBER_DELTA = 0.5
CURVE_GAIN = 4.0  # weighted_mse weight = 1 + CURVE_GAIN * |target|


def _weighted_mse(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return ((1.0 + CURVE_GAIN * target.abs()) * (pred - target) ** 2).mean()


def make_loss(name: str) -> Callable[[torch.Tensor, torch.Tensor], torch.Tensor]:
    if name == "mse":
        return F.mse_loss
    if name == "huber":
        return lambda pred, target: F.huber_loss(pred, target, delta=HUBER_DELTA)
    if name == "weighted_mse":
        return _weighted_mse
    raise ValueError(f"unknown loss {name!r}; use 'mse', 'huber' or 'weighted_mse'")


def steering_metrics(pred: torch.Tensor, target: torch.Tensor, curve_thresh: float = 0.1) -> dict[str, float]:
    """MAE and MSE over all samples, plus MAE over curve samples (|target| > curve_thresh)."""
    err = (pred - target).abs()
    curve = target.abs() > curve_thresh
    n_curve = int(curve.sum())
    return {
        "mae": err.mean().item(),
        "mse": (err ** 2).mean().item(),
        "mae_curve": err[curve].mean().item() if n_curve else float("nan"),
        "n_curve": n_curve,
    }
