"""Central configuration object with YAML loading and CLI-style overrides."""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

import torch
import yaml


@dataclass
class Config:
    """Hyper-parameters shared by training, quantization and evaluation.

    All defaults are intentionally small enough to run the complete study on a
    laptop CPU.  Scripts create a :class:`Config`, optionally load a YAML file
    and then apply explicit CLI overrides with :meth:`with_overrides`.
    """

    seed: int = 42
    img_size: int = 64
    patch: int = 8
    dim: int = 192
    depth: int = 6
    heads: int = 3
    mlp_ratio: float = 4.0
    dropout: float = 0.0
    batch_size: int = 64
    lr: float = 6e-4
    weight_decay: float = 0.05
    epochs: int = 12
    device: str = "cpu"

    num_classes: int = 37
    seg_classes: int = 3

    w_seg: float = 1.0
    w_cls: float = 1.0
    w_bin: float = 0.5

    feat_w: float = 0.5
    kd_w: float = 1.0
    kd_seg_w: float = 0.5
    kd_cls_w: float = 1.0
    kd_bin_w: float = 0.5
    temperature: float = 3.0

    data_root: str = "data"
    synthetic: bool = False
    num_workers: int = 0
    train_frac: float = 0.9
    max_train: int | None = None
    max_val: int | None = None
    max_test: int | None = None

    # Runtime knobs populated by the pipeline runner / scripts.
    run_name: str = "run"
    artifact_dir: str = "artifacts"
    results_dir: str = "results"

    def __post_init__(self) -> None:
        if self.img_size % self.patch != 0:
            raise ValueError("img_size must be divisible by patch")
        if self.dim % self.heads != 0:
            raise ValueError("dim must be divisible by heads")

    @classmethod
    def from_yaml(cls, path: str | Path) -> Config:
        """Load a configuration from YAML, ignoring unknown keys."""
        with open(path, encoding="utf-8") as handle:
            raw: dict[str, Any] = yaml.safe_load(handle) or {}
        return cls.from_dict(raw)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> Config:
        """Build a config from a dictionary, ignoring unknown keys."""
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in raw.items() if k in known})

    def with_overrides(self, **overrides: Any) -> Config:
        """Return a copy with non-``None`` keyword overrides applied."""
        clean = {k: v for k, v in overrides.items() if v is not None and hasattr(self, k)}
        return dataclasses.replace(self, **clean)

    def to_dict(self) -> dict[str, Any]:
        """Serializable representation (dataclass -> dict)."""
        return dataclasses.asdict(self)

    @property
    def grid_size(self) -> int:
        """Number of patch tokens per spatial side."""
        return self.img_size // self.patch

    @property
    def n_tokens(self) -> int:
        """Total number of patch tokens."""
        return self.grid_size**2


def load_config(path: str | Path | None = None, **overrides: Any) -> Config:
    """Load ``path`` when given, otherwise defaults, then apply overrides."""
    cfg = Config.from_yaml(path) if path else Config()
    cfg = cfg.with_overrides(**overrides)
    if cfg.device == "auto":
        cfg = cfg.with_overrides(device="cuda" if torch.cuda.is_available() else "cpu")
    return cfg
