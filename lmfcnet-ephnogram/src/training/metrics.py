"""Evaluation metrics: accuracy, precision, recall, F1, ROC-AUC, PR curve, confusion matrix."""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    mean_squared_error,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)


@dataclass
class EpochMetrics:
    accuracy: float
    precision: float
    recall: float
    f1: float
    mcc: float
    mse: float
    roc_auc: float
    confusion: np.ndarray
    pr_curve: tuple = field(default=None)
    f1_curve: tuple = field(default=None)


def compute_f1_curve(y_true: np.ndarray, y_prob: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute F1 score across the full range of decision thresholds.

    Args:
        y_true: Ground-truth binary labels, shape (N,).
        y_prob: Predicted probability of the positive class, shape (N,).

    Returns:
        Tuple ``(thresholds, f1_scores)`` suitable for plotting an F1 curve
        and picking the operating threshold that maximizes F1.
    """
    precisions, recalls, thresholds = precision_recall_curve(y_true, y_prob)
    # precision_recall_curve returns one more point than thresholds; align by dropping the last.
    precisions, recalls = precisions[:-1], recalls[:-1]
    f1_scores = np.where(
        (precisions + recalls) > 0, 2 * precisions * recalls / (precisions + recalls + 1e-12), 0.0
    )
    return thresholds, f1_scores


def compute_classification_metrics(
    y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray | None = None
) -> EpochMetrics:
    """Compute the full evaluation metric suite for one epoch/split.

    Args:
        y_true: Ground-truth integer labels, shape (N,).
        y_pred: Predicted integer labels, shape (N,).
        y_prob: Optional predicted probability of the positive class, shape (N,),
            required for ROC-AUC / PR curve / F1 curve (binary classification only).

    Returns:
        Populated :class:`EpochMetrics`.
    """
    if len(y_true) == 0:
        return EpochMetrics(
            accuracy=float("nan"), precision=float("nan"), recall=float("nan"),
            f1=float("nan"), mcc=float("nan"), mse=float("nan"), roc_auc=float("nan"),
            confusion=np.zeros((0, 0)), pr_curve=None, f1_curve=None,
        )

    n_classes = len(np.unique(np.concatenate([y_true, y_pred])))
    average = "binary" if n_classes <= 2 else "macro"

    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, average=average, zero_division=0)
    rec = recall_score(y_true, y_pred, average=average, zero_division=0)
    f1 = f1_score(y_true, y_pred, average=average, zero_division=0)
    mcc = matthews_corrcoef(y_true, y_pred) if len(np.unique(y_true)) > 1 else float("nan")
    mse = mean_squared_error(y_true, y_pred)
    cm = confusion_matrix(y_true, y_pred)

    roc_auc = float("nan")
    pr_curve = None
    f1_curve = None
    if y_prob is not None and len(np.unique(y_true)) == 2:
        try:
            roc_auc = roc_auc_score(y_true, y_prob)
            precisions, recalls, pr_thresholds = precision_recall_curve(y_true, y_prob)
            pr_curve = (precisions, recalls, pr_thresholds)
            f1_curve = compute_f1_curve(y_true, y_prob)
        except ValueError:
            pass

    return EpochMetrics(
        accuracy=acc, precision=prec, recall=rec, f1=f1, mcc=mcc, mse=mse,
        roc_auc=roc_auc, confusion=cm, pr_curve=pr_curve, f1_curve=f1_curve,
    )


def compute_model_size_kb(model: torch.nn.Module) -> float:
    """Estimate a model's float32 in-memory parameter size in KB.

    Args:
        model: The model to measure.

    Returns:
        Size in kilobytes (parameters only, float32).
    """
    n_params = sum(p.numel() for p in model.parameters())
    return n_params * 4 / 1024.0


def measure_inference_time(model: torch.nn.Module, ecg: torch.Tensor, pcg: torch.Tensor, n_runs: int = 50) -> float:
    """Measure average single-sample inference latency in milliseconds.

    Args:
        model: Model in eval mode. Must already be on the same device as
            ``ecg``/``pcg`` (this function does not move anything).
        ecg: Example ECG input, shape (1, 1, T_ecg), on the model's device.
        pcg: Example PCG input, shape (1, 1, T_pcg), on the model's device.
        n_runs: Number of timed forward passes to average over.

    Returns:
        Average inference time in milliseconds.
    """
    model.eval()
    device = next(model.parameters()).device
    ecg = ecg.to(device)
    pcg = pcg.to(device)
    with torch.no_grad():
        for _ in range(5):  # warmup
            model(ecg, pcg)
        if device.type == "cuda":
            torch.cuda.synchronize()
        start = time.perf_counter()
        for _ in range(n_runs):
            model(ecg, pcg)
        if device.type == "cuda":
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
    return (elapsed / n_runs) * 1000.0


def count_flops(
    model: torch.nn.Module,
    ecg_shape: tuple,
    pcg_shape: tuple,
    device: torch.device | str | None = None,
) -> int:
    """Estimate FLOPs via a forward hook counting multiply-adds for Conv1d/Linear layers.

    Args:
        model: The model to profile.
        ecg_shape: Example ECG input shape, e.g. (1, 1, 2500).
        pcg_shape: Example PCG input shape, e.g. (1, 1, 5000).
        device: Device to build the dummy input tensors on. If omitted,
            infers the model's own device from its parameters so the dummy
            tensors always match — this is what avoids
            ``RuntimeError: Expected all tensors to be on the same device``
            when the model lives on ``cuda:0``.

    Returns:
        Estimated total FLOPs (multiply-adds) for one forward pass.
    """
    if device is None:
        device = next(model.parameters()).device
    else:
        device = torch.device(device)

    flops = {"total": 0}
    hooks = []

    def conv_hook(module, inp, out):
        out_shape = out.shape  # (B, C_out, L_out)
        kernel_flops = module.kernel_size[0] * (module.in_channels // module.groups)
        flops["total"] += kernel_flops * out_shape[1] * out_shape[2]

    def linear_hook(module, inp, out):
        flops["total"] += module.in_features * module.out_features

    for m in model.modules():
        if isinstance(m, torch.nn.Conv1d):
            hooks.append(m.register_forward_hook(conv_hook))
        elif isinstance(m, torch.nn.Linear):
            hooks.append(m.register_forward_hook(linear_hook))

    model.eval()
    with torch.no_grad():
        model(torch.randn(*ecg_shape, device=device), torch.randn(*pcg_shape, device=device))

    for h in hooks:
        h.remove()
    return flops["total"]
