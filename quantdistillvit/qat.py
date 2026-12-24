"""FX quantization-aware training for INT8 and simulated INT4 weights."""

from __future__ import annotations

import copy
import logging
import types
from collections.abc import Callable

import torch
import torch.nn as nn
from torch.ao.quantization import FakeQuantize, QConfig
from torch.ao.quantization.observer import (
    MovingAverageMinMaxObserver,
    MovingAveragePerChannelMinMaxObserver,
)
from torch.ao.quantization.qconfig_mapping import QConfigMapping
from torch.ao.quantization.quantize_fx import convert_fx, prepare_qat_fx

LOGGER = logging.getLogger(__name__)


def _activation_fake_quant(bits: int) -> Callable:
    qmax = 2**bits - 1
    return FakeQuantize.with_args(
        observer=MovingAverageMinMaxObserver,
        quant_min=0,
        quant_max=qmax,
        dtype=torch.quint8,
        qscheme=torch.per_tensor_affine,
        reduce_range=False,
    )


def _weight_fake_quant(bits: int, per_channel: bool) -> Callable:
    qmin = -(2 ** (bits - 1))
    qmax = 2 ** (bits - 1) - 1
    observer = MovingAveragePerChannelMinMaxObserver if per_channel else MovingAverageMinMaxObserver
    return FakeQuantize.with_args(
        observer=observer,
        quant_min=qmin,
        quant_max=qmax,
        dtype=torch.qint8,
        qscheme=torch.per_channel_symmetric if per_channel else torch.per_tensor_symmetric,
        reduce_range=False,
        **({"ch_axis": 0} if per_channel else {}),
    )


def attach_hidden_capture(model: nn.Module, n_blocks: int) -> nn.Module:
    """Attach ``forward_with_hidden`` to an FX GraphModule using forward hooks.

    FX inlines the Transformer blocks into a flat graph, but the original
    submodules remain addressable.  The input to ``blocks.{i+1}.norm1`` is
    exactly the residual output of block ``i``; the input to the final ``norm``
    is the last block output.  Hooks therefore recover the same hidden states
    that :meth:`MultiTaskViT.forward_features` exposes.
    """

    def forward_with_hidden(self, x):  # type: ignore[no-untyped-def]
        """Return ``(task_logits, block_hidden_states)`` using temporary hooks."""
        captured: dict[int, torch.Tensor] = {}
        handles = []
        modules = dict(self.named_modules())
        for index in range(n_blocks):
            target = f"blocks.{index + 1}.norm1" if index + 1 < n_blocks else "norm"
            module = modules.get(target)
            if module is None:
                raise RuntimeError(f"cannot capture hidden state: missing module {target}")

            def hook(_module, inputs, _output, idx=index):
                """Capture the input activation of a norm layer."""
                captured[idx] = inputs[0]

            handles.append(module.register_forward_hook(hook))
        try:
            out = self.forward(x)
        finally:
            for handle in handles:
                handle.remove()
        hidden = [captured[index] for index in range(n_blocks)]
        return out, hidden

    model.forward_with_hidden = types.MethodType(forward_with_hidden, model)  # type: ignore[attr-defined]
    return model


def prepare_qat(
    model: nn.Module, w_bits: int = 8, a_bits: int = 8, per_channel: bool = True
) -> nn.Module:
    """Prepare an FX QAT model with custom INT8 or INT4 weight fake-quant.

    Activations are always fake-quantised to ``a_bits`` (8 by default).  INT4
    weights use ``quant_min=-8, quant_max=7`` with a per-channel or per-tensor
    symmetric observer.  The returned GraphModule keeps the original parameters
    as master weights and exposes ``forward_with_hidden`` for distillation.
    """
    if w_bits not in (4, 8):
        raise ValueError("w_bits must be 4 or 8")
    if a_bits != 8:
        LOGGER.warning("a_bits=%d requested; this build supports 8-bit activations", a_bits)
    candidate = copy.deepcopy(model).train()
    qconfig = QConfig(
        activation=_activation_fake_quant(a_bits),
        weight=_weight_fake_quant(w_bits, per_channel),
    )
    example = (torch.randn(1, 3, candidate.cfg.img_size, candidate.cfg.img_size),)
    prepared = prepare_qat_fx(candidate, QConfigMapping().set_global(qconfig), example_inputs=example)
    prepared.qdv_w_bits = w_bits  # type: ignore[attr-defined]
    prepared.qdv_a_bits = a_bits  # type: ignore[attr-defined]
    prepared.qdv_per_channel = per_channel  # type: ignore[attr-defined]
    prepared.qdv_cfg = candidate.cfg  # type: ignore[attr-defined]
    return attach_hidden_capture(prepared, candidate.cfg.depth)


def convert_quantized(model: nn.Module) -> nn.Module:
    """Convert INT8 QAT to a deployable quantized module; keep INT4 simulated.

    INT4 has no native CPU kernel, so the fake-quantised model is returned in
    eval mode (observers frozen) and flagged ``qdv_simulated=True``.
    """
    bits = int(getattr(model, "qdv_w_bits", 8))
    depth = int(model.qdv_cfg.depth)
    model.cpu()
    if bits == 8:
        torch.backends.quantized.engine = "qnnpack"
        model.eval()
        converted = convert_fx(model)
        converted.eval()
        converted.qdv_w_bits = 8  # type: ignore[attr-defined]
        converted.qdv_simulated = False  # type: ignore[attr-defined]
        return attach_hidden_capture(converted, depth)
    model.eval()
    # Otherwise the activation ranges keep adapting to the data being scored.
    freeze_observers(model)
    model.qdv_simulated = True  # type: ignore[attr-defined]
    return model


def freeze_observers(model: nn.Module) -> None:
    """Disable observer updates while keeping fake-quant enabled (INT4 eval)."""
    from torch.ao.quantization import disable_observer

    model.apply(disable_observer)
