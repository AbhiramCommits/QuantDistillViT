"""Small shared utilities: seeding, timing, JSON serialisation, model sizing."""

from __future__ import annotations

import json
import math
import os
import random
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn


def set_seed(seed: int = 42) -> None:
    """Seed Python, NumPy and PyTorch and request deterministic CPU kernels."""
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


@contextmanager
def timer() -> Iterator[dict[str, float]]:
    """Context manager yielding a dict that receives ``elapsed_s`` on exit."""
    box: dict[str, float] = {}
    start = time.perf_counter()
    try:
        yield box
    finally:
        box["elapsed_s"] = time.perf_counter() - start


def _json_default(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Object of type {type(value)!r} is not JSON serializable")


def json_dump(obj: Any, path: str | Path, indent: int = 2) -> Path:
    """Write ``obj`` as JSON, creating parent directories, and return the path."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(obj, handle, indent=indent, default=_json_default, sort_keys=False)
        handle.write("\n")
    return path


def json_load(path: str | Path) -> Any:
    """Read JSON from ``path``."""
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def count_params(model: nn.Module, trainable_only: bool = False) -> int:
    """Count parameters, optionally only those requiring gradients."""
    params = model.parameters()
    return sum(p.numel() for p in params if p.requires_grad or not trainable_only)


def model_size_bytes(model: nn.Module, bytes_per_param: float = 4.0) -> int:
    """Analytic storage size of a model's parameters (float32 by default)."""
    return int(math.ceil(count_params(model) * bytes_per_param))


def human_mb(n_bytes: float) -> float:
    """Convert bytes to mebibytes rounded to four decimals."""
    return round(float(n_bytes) / (1024.0 * 1024.0), 4)


def ensure_dir(path: str | Path) -> Path:
    """Create ``path`` if needed and return it as a :class:`Path`."""
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def checkpoint_dir() -> Path:
    """Checkpoint directory, overridable with ``QDV_CKPT_DIR`` for smoke runs."""
    return Path(os.environ.get("QDV_CKPT_DIR", "artifacts/ckpt"))


def sync_device(device: str | torch.device) -> None:
    """Synchronise CUDA if the active device is a GPU (no-op on CPU)."""
    if torch.device(device).type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize()
