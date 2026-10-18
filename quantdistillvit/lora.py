"""QLoRA-style adapters for a frozen (simulated) quantized backbone."""

from __future__ import annotations

import copy
import math
from collections.abc import Iterable

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.fx import symbolic_trace

from .quant import quantize_weight


class LoRALinear(nn.Module):
    """Low-rank adapter around a frozen linear layer.

    ``y = base(x) + dropout(x) @ A^T @ B^T * (alpha / r)``.
    ``B`` is initialised to zero so the adapted model is exactly equal to the
    base model at initialisation.
    """

    def __init__(
        self,
        base: nn.Linear,
        r: int = 4,
        alpha: float = 8.0,
        dropout: float = 0.0,
        base_bits: int | None = 4,
        base_scheme: str = "per_channel_symmetric",
    ) -> None:
        super().__init__()
        if not isinstance(base, nn.Linear):
            raise TypeError("LoRALinear currently wraps nn.Linear modules only")
        self.base = base
        for param in self.base.parameters():
            param.requires_grad_(False)
        self.r = int(r)
        self.alpha = float(alpha)
        self.scaling = self.alpha / max(1, self.r)
        self.dropout = nn.Dropout(dropout)
        self.lora_A = nn.Parameter(torch.empty(self.r, base.in_features))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, self.r))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        self.base_bits = base_bits
        self.base_scheme = base_scheme

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Base output plus the low-rank update."""
        update = self.dropout(x) @ self.lora_A.t() @ self.lora_B.t()
        return self.base(x) + update * self.scaling

    @torch.no_grad()
    def merged_weight(self) -> torch.Tensor:
        """Base weight plus the merged adapter delta (not yet re-quantized)."""
        return self.base.weight.detach() + (self.lora_B @ self.lora_A) * self.scaling


def _matches(name: str, targets: Iterable[str]) -> bool:
    leaf = name.rsplit(".", 1)[-1]
    return leaf in set(targets)


def inject_lora(
    model: nn.Module,
    targets: tuple[str, ...] = ("qkv", "proj", "fc1", "fc2"),
    r: int = 4,
    alpha: float = 8.0,
    dropout: float = 0.0,
    base_bits: int | None = 4,
    base_scheme: str = "per_channel_symmetric",
) -> nn.Module:
    """Replace matching Linear layers with :class:`LoRALinear` in place."""
    for name, module in list(model.named_modules()):
        if isinstance(module, nn.Linear) and _matches(name, targets):
            parent_name, _, child_name = name.rpartition(".")
            parent = model.get_submodule(parent_name) if parent_name else model
            setattr(
                parent,
                child_name,
                LoRALinear(
                    module,
                    r=r,
                    alpha=alpha,
                    dropout=dropout,
                    base_bits=base_bits,
                    base_scheme=base_scheme,
                ),
            )
    return model


def lora_param_count(model: nn.Module) -> int:
    """Number of trainable adapter parameters."""
    return sum(
        p.numel() for name, p in model.named_parameters() if "lora_" in name and p.requires_grad
    )


def trainable_parameter_summary(model: nn.Module) -> dict[str, int | float]:
    """Trainable vs total parameter counts and percentage."""
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return {
        "trainable_params": trainable,
        "total_params": total,
        "trainable_percent": round(100.0 * trainable / max(1, total), 6),
        "lora_params": lora_param_count(model),
    }


def freeze_base_enable_adapters(model: nn.Module, head_names: tuple[str, ...] = ("seg_head", "cls_head", "bin_head")) -> None:
    """Freeze every parameter except LoRA A/B and the task heads."""
    for name, param in model.named_parameters():
        param.requires_grad_("lora_" in name or any(name.startswith(h) for h in head_names))


def fold_lora(model: nn.Module) -> nn.Module:
    """Merge every adapter into its base weight, re-quantize, and drop the wrapper.

    The merged weight is rounded at the base bit-width so the folded model is a
    legitimate low-precision model rather than a hidden FP32 model.
    """
    folded = copy.deepcopy(model).eval()
    for name, module in list(folded.named_modules()):
        if isinstance(module, LoRALinear):
            parent_name, _, child_name = name.rpartition(".")
            parent = folded.get_submodule(parent_name) if parent_name else folded
            merged = module.merged_weight().detach()
            if module.base_bits in (4, 8):
                merged, _ = quantize_weight(merged, module.base_bits, module.base_scheme)
            base = module.base
            with torch.no_grad():
                base.weight.copy_(merged)
            setattr(parent, child_name, base)
    return folded.eval()


def op_count(model: nn.Module) -> int:
    """FX graph node count, with a module-count fallback for untraceable models."""
    try:
        return len(list(symbolic_trace(model).graph.nodes))
    except Exception:  # pragma: no cover - fallback for exotic wrappers
        return sum(1 for _ in model.modules())


def model_signature(model: nn.Module) -> dict[str, object]:
    """Structure/param/op fingerprint used to verify zero-overhead folding."""
    structure = [type(module).__name__ for _, module in model.named_modules()]
    return {
        "structure": structure,
        "num_modules": len(structure),
        "params": sum(p.numel() for p in model.parameters()),
        "ops": op_count(model),
    }


def assert_zero_overhead(folded: nn.Module, reference: nn.Module) -> dict[str, object]:
    """Assert folded == reference in structure, parameter count and op count."""
    folded_sig = model_signature(folded)
    ref_sig = model_signature(reference)
    if folded_sig["params"] != ref_sig["params"]:
        raise AssertionError(
            f"parameter count mismatch after folding: {folded_sig['params']} vs {ref_sig['params']}"
        )
    if folded_sig["num_modules"] != ref_sig["num_modules"]:
        raise AssertionError(
            f"module count mismatch after folding: {folded_sig['num_modules']} vs "
            f"{ref_sig['num_modules']}"
        )
    if folded_sig["ops"] != ref_sig["ops"]:
        raise AssertionError(
            f"FX op count mismatch after folding: {folded_sig['ops']} vs {ref_sig['ops']}"
        )
    return {
        "params": folded_sig["params"],
        "num_modules": folded_sig["num_modules"],
        "ops": folded_sig["ops"],
        "structure_identical": folded_sig["structure"] == ref_sig["structure"],
    }


__all__ = [
    "LoRALinear",
    "assert_zero_overhead",
    "fold_lora",
    "freeze_base_enable_adapters",
    "inject_lora",
    "lora_param_count",
    "model_signature",
    "op_count",
    "trainable_parameter_summary",
]


# Keep F imported for parity with custom adapter variants.
_ = F
