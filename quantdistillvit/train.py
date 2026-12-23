"""Multi-task training loop with optional distillation hooks."""

from __future__ import annotations

import json
import logging
import math
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import Config
from .metrics import evaluate, metrics_summary
from .utils import ensure_dir, human_mb, model_size_bytes, set_seed

LOGGER = logging.getLogger(__name__)


def multitask_loss(
    outputs: dict[str, torch.Tensor], batch: dict[str, torch.Tensor], cfg: Config
) -> tuple[torch.Tensor, dict[str, float]]:
    """Weighted sum of segmentation, classification and binary cross-entropy."""
    seg = F.cross_entropy(outputs["seg"], batch["seg"])
    cls = F.cross_entropy(outputs["cls"], batch["cls"])
    binary = F.cross_entropy(outputs["binary"], batch["binary"])
    total = cfg.w_seg * seg + cfg.w_cls * cls + cfg.w_bin * binary
    return total, {
        "loss": float(total.detach()),
        "loss_seg": float(seg.detach()),
        "loss_cls": float(cls.detach()),
        "loss_bin": float(binary.detach()),
    }


def _cosine_factor(epoch: int, epochs: int, warmup_epochs: int = 1) -> float:
    if epoch < warmup_epochs:
        return (epoch + 1) / max(1, warmup_epochs)
    progress = (epoch - warmup_epochs) / max(1, epochs - warmup_epochs)
    return 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))


def train(
    model: nn.Module,
    loaders: dict[str, Any],
    cfg: Config,
    loss_fn: Callable[..., tuple[torch.Tensor, dict[str, float]]] | None = None,
    hooks: dict[str, Any] | None = None,
    checkpoint_path: str | Path | None = None,
    run_name: str | None = None,
) -> dict[str, Any]:
    """Train ``model`` with AdamW, cosine LR, clipping and best-checkpointing.

    Args:
        model: Model to optimise.
        loaders: Dict containing at least ``train`` and ``val`` dataloaders.
        cfg: Hyper-parameters.
        loss_fn: Optional criterion with signature
            ``(model, batch, outputs, hidden) -> (loss, components)``.  When
            omitted, the weighted multi-task cross-entropy is used.
        hooks: Optional dict. With ``{"distill": criterion, "teacher": model}``
            each step also evaluates the dual distillation criterion.
        checkpoint_path: Where to save the best state dict.
        run_name: Name for the JSONL log (defaults to ``cfg.run_name``).

    Returns:
        Dict with training history, best validation score, best epoch and wall
        clock time.  The model is restored to its best validation state.
    """
    set_seed(cfg.seed)
    device = torch.device(cfg.device)
    model.to(device)
    run_name = run_name or cfg.run_name
    log_path = Path(cfg.artifact_dir) / "logs" / f"{run_name}.jsonl"
    ensure_dir(log_path.parent)

    teacher = None
    distill = None
    if hooks:
        teacher = hooks.get("teacher")
        distill = hooks.get("distill")
        if teacher is not None:
            teacher.to(device).eval()
            for param in teacher.parameters():
                param.requires_grad_(False)

    if distill is not None:
        distill.to(device)
    trainable = list(model.parameters())
    if distill is not None and any(p.requires_grad for p in distill.parameters()):
        trainable += list(distill.parameters())
    optimizer = torch.optim.AdamW(trainable, lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda epoch: _cosine_factor(epoch, max(1, cfg.epochs))
    )

    best_score = -1.0
    best_epoch = -1
    best_state: dict[str, torch.Tensor] | None = None
    history: list[dict[str, Any]] = []
    start = time.perf_counter()

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        running: dict[str, float] = {}
        n_batches = 0
        epoch_start = time.perf_counter()
        for batch in loaders["train"]:
            images = batch["image"].to(device)
            batch_dev = {k: v.to(device) for k, v in batch.items()}
            optimizer.zero_grad(set_to_none=True)

            if distill is not None:
                outputs, hidden = model.forward_with_hidden(images)
                with torch.no_grad():
                    teacher_out, teacher_hidden = teacher.forward_with_hidden(images)
                loss, components = distill(
                    outputs, hidden, teacher_out, teacher_hidden, batch_dev
                )
            else:
                outputs = model(images)
                hidden = []
                if loss_fn is None:
                    loss, components = multitask_loss(outputs, batch_dev, cfg)
                else:
                    loss, components = loss_fn(model, batch_dev, outputs, hidden)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            for key, value in components.items():
                running[key] = running.get(key, 0.0) + float(value)
            n_batches += 1

        scheduler.step()
        train_metrics = {k: v / max(1, n_batches) for k, v in running.items()}
        val_metrics = evaluate(model, loaders["val"], device)
        score = val_metrics["multi_task_score"]
        record = {
            "epoch": epoch,
            "lr": optimizer.param_groups[0]["lr"],
            "train": train_metrics,
            "val": val_metrics,
            "epoch_time_s": round(time.perf_counter() - epoch_start, 3),
        }
        history.append(record)
        with open(log_path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(record) + "\n")
        LOGGER.info(
            "epoch %d/%d loss=%.4f val[%s] (%.1fs)",
            epoch,
            cfg.epochs,
            train_metrics.get("loss", float("nan")),
            metrics_summary(val_metrics),
            record["epoch_time_s"],
        )
        if score > best_score:
            best_score = score
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    elapsed = time.perf_counter() - start
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()

    result = {
        "run_name": run_name,
        "epochs": cfg.epochs,
        "best_epoch": best_epoch,
        "best_val_score": float(best_score),
        "train_time_s": round(elapsed, 3),
        "history": history,
        "log_path": str(log_path),
    }
    if checkpoint_path is not None:
        checkpoint_path = Path(checkpoint_path)
        ensure_dir(checkpoint_path.parent)
        torch.save(
            {
                "state_dict": model.state_dict(),
                "cfg": cfg.to_dict(),
                "metrics": history[best_epoch - 1]["val"] if best_epoch > 0 else {},
                "best_val_score": best_score,
                "role": run_name,
            },
            checkpoint_path,
        )
        result["checkpoint"] = str(checkpoint_path)
    return result


def load_checkpoint(path: str | Path, map_location: str = "cpu") -> tuple[nn.Module, Config, dict]:
    """Rebuild a :class:`MultiTaskViT` from a checkpoint written by :func:`train`."""
    from .model import MultiTaskViT

    payload = torch.load(path, map_location=map_location, weights_only=False)
    cfg = Config.from_dict(payload["cfg"])
    model = MultiTaskViT(cfg)
    model.load_state_dict(payload["state_dict"])
    model.eval()
    return model, cfg, payload


def checkpoint_summary(model: nn.Module, test_metrics: dict[str, float]) -> dict[str, Any]:
    """Common baseline summary fields (params, FP32 size, metrics)."""
    n_params = sum(p.numel() for p in model.parameters())
    return {
        "params": n_params,
        "size_mb": human_mb(model_size_bytes(model)),
        "test": test_metrics,
        "multi_task_score": test_metrics["multi_task_score"],
    }
