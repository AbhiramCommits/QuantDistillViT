"""QuantDistillViT: quantization, distillation and QLoRA for multi-task ViTs."""

from __future__ import annotations

__version__ = "0.1.0"

from .config import Config, load_config  # noqa: E402
from .model import MultiTaskViT, student_cfg, teacher_cfg  # noqa: E402

__all__ = ["Config", "load_config", "MultiTaskViT", "student_cfg", "teacher_cfg", "__version__"]
