"""Evaluation metrics for the three perception tasks."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader


@torch.no_grad()
def _predict(model: nn.Module, loader: DataLoader, device: torch.device) -> tuple[dict, dict]:
    model.eval()
    preds: dict[str, list[torch.Tensor]] = {"seg": [], "cls": [], "binary": []}
    targets: dict[str, list[torch.Tensor]] = {"seg": [], "cls": [], "binary": []}
    for batch in loader:
        images = batch["image"].to(device)
        out = model(images)
        for key in preds:
            preds[key].append(out[key].argmax(dim=1).cpu())
            targets[key].append(batch[key].cpu())
    return (
        {k: torch.cat(v) for k, v in preds.items()},
        {k: torch.cat(v) for k, v in targets.items()},
    )


def seg_miou(pred: torch.Tensor, target: torch.Tensor, num_classes: int = 3) -> float:
    """Mean IoU over classes present in either prediction or target."""
    pred = pred.reshape(-1).long()
    target = target.reshape(-1).long()
    ious: list[float] = []
    for cls in range(num_classes):
        p = pred == cls
        t = target == cls
        union = (p | t).sum().item()
        if union == 0:
            continue
        ious.append((p & t).sum().item() / union)
    return float(np.mean(ious)) if ious else 0.0


def pixel_acc(pred: torch.Tensor, target: torch.Tensor) -> float:
    """Fraction of correctly classified pixels."""
    return float((pred.reshape(-1) == target.reshape(-1)).float().mean().item())


def cls_top1(pred: torch.Tensor, target: torch.Tensor) -> float:
    """Top-1 classification accuracy."""
    return float((pred.reshape(-1) == target.reshape(-1)).float().mean().item())


def binary_f1(pred: torch.Tensor, target: torch.Tensor) -> float:
    """F1 for the positive (object-present / dog) class."""
    p = pred.reshape(-1).long() == 1
    t = target.reshape(-1).long() == 1
    tp = int((p & t).sum().item())
    fp = int((p & ~t).sum().item())
    fn = int((~p & t).sum().item())
    if tp == 0:
        return 0.0
    precision = tp / (tp + fp)
    recall = tp / (tp + fn)
    return float(2 * precision * recall / (precision + recall))


def evaluate(model: nn.Module, loader: DataLoader, device: str | torch.device = "cpu") -> dict[str, float]:
    """Evaluate all heads and aggregate them into ``multi_task_score``.

    ``multi_task_score`` is the unweighted mean of segmentation mIoU, 37-way
    top-1 accuracy and binary F1, so every task contributes on the same 0-1 scale.
    """
    device = torch.device(device)
    preds, targets = _predict(model.to(device), loader, device)
    result = {
        "seg_miou": seg_miou(preds["seg"], targets["seg"]),
        "pixel_acc": pixel_acc(preds["seg"], targets["seg"]),
        "cls_top1": cls_top1(preds["cls"], targets["cls"]),
        "binary_f1": binary_f1(preds["binary"], targets["binary"]),
        "n_samples": int(targets["cls"].numel()),
    }
    result["multi_task_score"] = float(
        np.mean([result["seg_miou"], result["cls_top1"], result["binary_f1"]])
    )
    return result


def per_task_regression(base: dict[str, float], cand: dict[str, float]) -> dict[str, float]:
    """Signed deltas ``cand - base`` for every task metric (negative = worse)."""
    keys = ("seg_miou", "cls_top1", "binary_f1", "multi_task_score")
    return {f"delta_{key}": float(cand[key] - base[key]) for key in keys}


def confusion_matrix(pred: torch.Tensor, target: torch.Tensor, num_classes: int = 3) -> np.ndarray:
    """Row-major confusion matrix with targets on rows and predictions on columns."""
    matrix = np.zeros((num_classes, num_classes), dtype=np.int64)
    for t, p in zip(target.reshape(-1).tolist(), pred.reshape(-1).tolist(), strict=True):
        matrix[int(t), int(p)] += 1
    return matrix


def metrics_summary(result: dict[str, Any]) -> str:
    """One-line human readable summary of an evaluation dict."""
    return (
        f"mIoU={result['seg_miou']:.4f} top1={result['cls_top1']:.4f} "
        f"F1={result['binary_f1']:.4f} score={result['multi_task_score']:.4f}"
    )
