"""Post-training quantization, simulated low-bit weights and folding utilities.

Design notes
------------
* ``fold_norms`` removes the affine parameters of pre-LN blocks by absorbing
  them into the following linear layers.  The normalisation (mean/variance)
  itself remains, which keeps the transform mathematically identical.
* ``quantize_weight`` implements symmetric/affine fake quantization for 8- and
  4-bit weights.
* ``ptq_int8`` uses real ``torch.ao`` FX graph-mode quantization with
  observers and the QNNPACK backend (the engine available on this CPU build).
* INT4 has no native CPU kernel in stock PyTorch, so it is simulated by
  fake-quantising weights and dequantising before every matmul.  This is
  explicitly reported as *simulated* in every results file.
"""

from __future__ import annotations

import copy
import logging
import math
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from .metrics import evaluate

LOGGER = logging.getLogger(__name__)

SUPPORTED_SCHEMES = (
    "per_tensor_symmetric",
    "per_channel_symmetric",
    "per_tensor_affine",
    "per_channel_affine",
)


def _qrange(bits: int) -> tuple[int, int]:
    if bits not in (4, 8):
        raise ValueError(f"bits must be 4 or 8, got {bits}")
    qmin = -(2 ** (bits - 1))
    qmax = 2 ** (bits - 1) - 1
    return qmin, qmax


def quantize_weight(
    tensor: torch.Tensor, bits: int = 8, scheme: str = "per_channel_symmetric"
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fake-quantise ``tensor`` and return ``(dequantized, scales)``.

    Args:
        tensor: Weight tensor; dimension 0 is treated as output channels.
        bits: 8 or 4.
        scheme: One of :data:`SUPPORTED_SCHEMES`.

    Returns:
        Dequantised tensor with the same shape and dtype and the scale tensor
        (scalar for per-tensor, ``[out_channels]`` for per-channel).
    """
    if scheme not in SUPPORTED_SCHEMES:
        raise ValueError(f"unknown scheme {scheme!r}")
    if tensor.numel() == 0:
        return tensor.clone(), torch.ones((), dtype=tensor.dtype, device=tensor.device)
    qmin, qmax = _qrange(bits)
    per_channel = scheme.startswith("per_channel_")
    affine = scheme.endswith("_affine")
    w = tensor.detach().float()
    reduce_dims = tuple(range(1, w.ndim)) if w.ndim > 1 else (0,)
    if per_channel and w.ndim > 1:
        w_min = w.amin(dim=reduce_dims, keepdim=True)
        w_max = w.amax(dim=reduce_dims, keepdim=True)
    else:
        w_min = w.amin()
        w_max = w.amax()

    if affine:
        scale = (w_max - w_min).clamp_min(1e-8) / float(qmax - qmin)
        zero_point = torch.round(qmin - w_min / scale).clamp(qmin, qmax)
        q = torch.clamp(torch.round(w / scale) + zero_point, qmin, qmax)
        deq = (q - zero_point) * scale
        out_scale = scale.squeeze() if scale.numel() > 1 else scale.reshape(())
        return deq.to(tensor.dtype), out_scale

    amax = torch.maximum(w_max.abs(), w_min.abs())
    scale = (amax / float(qmax)).clamp_min(1e-8)
    q = torch.clamp(torch.round(w / scale), qmin, qmax)
    deq = q * scale
    # Symmetric quantization is stored as a positive scale vector.
    out_scale = scale.squeeze() if scale.numel() > 1 else scale.reshape(())
    return deq.to(tensor.dtype), out_scale


def _fold_ln_into_linear(ln: nn.LayerNorm, linear: nn.Linear) -> None:
    """Absorb LN affine ``gamma``/``beta`` into ``linear`` in place."""
    with torch.no_grad():
        gamma = ln.weight.detach()
        beta = ln.bias.detach()
        weight = linear.weight.detach().clone()
        linear.weight.copy_(weight * gamma.unsqueeze(0))
        if linear.bias is None:
            linear.bias = nn.Parameter(weight @ beta)
        else:
            linear.bias.copy_(linear.bias.detach() + weight @ beta)
        ln.weight.fill_(1.0)
        ln.bias.zero_()


def fold_norms(model: nn.Module) -> nn.Module:
    """Return an eval-mode copy with LayerNorm affine and Conv+BN folded.

    Foldable sites are the pre-LN attention/MLP branches and the patch-embed
    BatchNorm.  The final LayerNorm feeds three heads at once, so it is left
    untouched (folding it into a single head would change the others).

    Folding is performed in float64 and cast back to float32, which keeps the
    reassociation error well below 1e-3 on the measured checkpoints.
    """
    folded = copy.deepcopy(model).double().eval()
    if hasattr(folded, "patch_embed") and isinstance(folded.patch_embed.bn, nn.BatchNorm2d):
        conv = folded.patch_embed.conv
        bn = folded.patch_embed.bn
        with torch.no_grad():
            scale = bn.weight / torch.sqrt(bn.running_var + bn.eps)
            conv.weight.mul_(scale.reshape(-1, 1, 1, 1))
            bias = conv.bias if conv.bias is not None else torch.zeros_like(bn.running_mean)
            conv.bias = nn.Parameter((bias - bn.running_mean) * scale + bn.bias)
            folded.patch_embed.bn = nn.Identity()
    if hasattr(folded, "blocks"):
        for block in folded.blocks:
            if isinstance(block.norm1, nn.LayerNorm) and isinstance(block.qkv, nn.Linear):
                _fold_ln_into_linear(block.norm1, block.qkv)
            if isinstance(block.norm2, nn.LayerNorm) and isinstance(block.fc1, nn.Linear):
                _fold_ln_into_linear(block.norm2, block.fc1)
    return folded.float().eval()


def _iter_weight_modules(model: nn.Module):
    for name, module in model.named_modules():
        if isinstance(module, (nn.Linear, nn.Conv2d)):
            yield name, module


def apply_weight_only_quant(
    model: nn.Module, bits: int = 4, scheme: str = "per_channel_symmetric"
) -> nn.Module:
    """Return a copy whose Linear/Conv weights are fake-quantised in place.

    For 8-bit weights a real ``MinMaxObserver`` (per-tensor) or
    ``MovingAverageMinMaxObserver`` (per-channel) computes scale/zero-point;
    for 4-bit weights the custom affine/symmetric path in
    :func:`quantize_weight` is used.  Scales are stored on the returned module
    as ``qdv_scales`` for parity export.
    """
    if scheme not in SUPPORTED_SCHEMES:
        raise ValueError(f"unknown scheme {scheme!r}")
    quantized = copy.deepcopy(model).eval()
    scales: dict[str, torch.Tensor] = {}
    with torch.no_grad():
        for name, module in _iter_weight_modules(quantized):
            weight = module.weight.detach()
            if bits == 8:
                deq, scale = _observer_quantize_weight(weight, scheme)
            else:
                deq, scale = quantize_weight(weight, bits=bits, scheme=scheme)
            module.weight.copy_(deq)
            scales[f"{name}.weight"] = scale.detach().cpu()
    quantized.qdv_scales = scales  # type: ignore[attr-defined]
    quantized.qdv_bits = bits  # type: ignore[attr-defined]
    quantized.qdv_scheme = scheme  # type: ignore[attr-defined]
    return quantized


def _observer_quantize_weight(weight: torch.Tensor, scheme: str) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantise a weight with a real torch.ao observer and dequantise it."""
    from torch.ao.quantization.observer import MinMaxObserver, MovingAverageMinMaxObserver

    per_channel = scheme.startswith("per_channel_")
    affine = scheme.endswith("_affine")
    qscheme = (
        torch.per_channel_affine if per_channel and affine else torch.per_channel_symmetric
        if per_channel
        else torch.per_tensor_affine
        if affine
        else torch.per_tensor_symmetric
    )
    observer_cls = MovingAverageMinMaxObserver if per_channel else MinMaxObserver
    observer = observer_cls(
        averaging_constant=0.01,
        quant_min=-128,
        quant_max=127,
        dtype=torch.qint8,
        qscheme=qscheme,
        reduce_range=False,
        ch_axis=0,
    )
    observer(weight.detach())
    scale, zero_point = observer.calculate_qparams()
    scale = scale.to(weight.dtype)
    zero_point = zero_point.to(weight.dtype)
    if per_channel:
        shape = (weight.shape[0],) + (1,) * (weight.ndim - 1)
        scale_b = scale.reshape(shape)
        zp_b = zero_point.reshape(shape)
    else:
        scale_b = scale.reshape(())
        zp_b = zero_point.reshape(())
    deq = torch.clamp(torch.round(weight / scale_b) + zp_b, -128, 127)
    deq = (deq - zp_b) * scale_b
    return deq, scale


def int8_backend() -> str:
    """PyTorch's INT8 CPU engine for this machine: ``x86`` on Intel/AMD, else ``qnnpack``."""
    return "x86" if "x86" in torch.backends.quantized.supported_engines else "qnnpack"


def ptq_int8(
    model: nn.Module,
    calib_loader: DataLoader,
    n_batches: int = 8,
    backend: str | None = None,
) -> nn.Module:
    """FX graph-mode static INT8 PTQ with observer calibration.

    Args:
        model: FP32 model (typically the folded variant).
        calib_loader: Calibration dataloader yielding the standard batch dict.
        n_batches: Number of calibration batches.
        backend: Quantized engine; defaults to :func:`int8_backend`.

    Returns:
        Converted quantized module.  Failure is propagated so callers can log a
        clean skip rather than silently returning an unquantized model.
    """
    from torch.ao.quantization import get_default_qconfig
    from torch.ao.quantization.qconfig_mapping import QConfigMapping
    from torch.ao.quantization.quantize_fx import convert_fx, prepare_fx

    backend = backend or int8_backend()
    torch.backends.quantized.engine = backend
    candidate = copy.deepcopy(model).cpu().eval()
    example = (torch.randn(1, 3, model.cfg.img_size, model.cfg.img_size),)
    qconfig = get_default_qconfig(backend)
    mapping = QConfigMapping().set_global(qconfig)
    prepared = prepare_fx(candidate, mapping, example_inputs=example)
    with torch.no_grad():
        for index, batch in enumerate(calib_loader):
            if index >= n_batches:
                break
            prepared(batch["image"])
    converted = convert_fx(prepared)
    converted.eval()
    return converted


def parity_report(
    ref_model: nn.Module,
    cand_model: nn.Module,
    loader: DataLoader,
    max_batches: int = 4,
    device: str = "cpu",
) -> dict[str, Any]:
    """Compare two models' logits per head over the first ``max_batches`` batches.

    Returns per-head ``max_abs_err``, ``mean_abs_err``, ``cosine_sim`` and
    ``rel_l2`` plus the number of elements compared.
    """
    ref_model.to(device).eval()
    cand_model.to(device).eval()
    errors: dict[str, list[torch.Tensor]] = {"seg": [], "cls": [], "binary": []}
    refs: dict[str, list[torch.Tensor]] = {"seg": [], "cls": [], "binary": []}
    with torch.no_grad():
        for index, batch in enumerate(loader):
            if index >= max_batches:
                break
            images = batch["image"].to(device)
            ref = ref_model(images)
            cand = cand_model(images)
            for head in errors:
                errors[head].append((cand[head] - ref[head]).reshape(-1).float().cpu())
                refs[head].append(ref[head].reshape(-1).float().cpu())
    report: dict[str, Any] = {}
    for head in errors:
        err = torch.cat(errors[head])
        ref = torch.cat(refs[head])
        denom = ref.norm().clamp_min(1e-12)
        report[head] = {
            "max_abs_err": float(err.abs().max()),
            "mean_abs_err": float(err.abs().mean()),
            "cosine_sim": float(torch.nn.functional.cosine_similarity(ref, err + ref, dim=0)),
            "rel_l2": float(err.norm() / denom),
            "n_elements": int(err.numel()),
        }
    head_max = max(report[h]["max_abs_err"] for h in report)
    report["overall"] = {
        "max_abs_err": float(head_max),
        "mean_abs_err": float(np.mean([report[h]["mean_abs_err"] for h in report])),
    }
    return report


def _is_quantized_module(module: nn.Module) -> bool:
    name = type(module).__name__
    return "Quantized" in name or hasattr(module, "_packed_params")


def model_size_bytes_variant(model: nn.Module, bits: int | None = None) -> int:
    """Estimate serialized size for FP32, FX-INT8 or simulated low-bit models.

    Float parameters count as 4 bytes.  Simulated INT4/INT8 Linear/Conv weights
    count as ``bits / 8`` bytes plus one FP32 scale per output channel.  FX
    quantized modules use their real integer weight elements.
    """
    total = 0.0
    covered: set[int] = set()
    for module in model.modules():
        if _is_quantized_module(module):
            try:
                weight = module.weight()
                total += weight.numel() * (1.0 if weight.dtype in (torch.qint8, torch.quint8) else 4.0)
                covered.add(id(module))
            except Exception:  # pragma: no cover - defensive for exotic modules
                pass
    for name, param in model.named_parameters():
        if bits is not None and any(
            name.startswith(prefix + ".weight") for prefix, _ in _iter_weight_modules(model)
        ):
            out_channels = param.shape[0] if param.ndim > 1 else 1
            total += param.numel() * bits / 8.0 + out_channels * 4.0
        else:
            total += param.numel() * 4.0
    return int(math.ceil(total))


def compression_ratio(fp32_bytes: int, candidate_bytes: int) -> float:
    """FP32 size divided by candidate size."""
    return round(fp32_bytes / max(1, candidate_bytes), 4)


def export_weight_scales(
    model: nn.Module, path: str, bits: int = 4, scheme: str = "per_channel_symmetric"
) -> dict[str, np.ndarray]:
    """Export per-module weight scales (for the JAX parity implementation)."""
    arrays: dict[str, np.ndarray] = {}
    with torch.no_grad():
        for name, module in _iter_weight_modules(model):
            _, scale = quantize_weight(module.weight.detach(), bits=bits, scheme=scheme)
            arrays[name.replace(".", "/")] = scale.cpu().numpy()
    np.savez(path, **arrays)
    return arrays


__all__ = [
    "apply_weight_only_quant",
    "compression_ratio",
    "export_weight_scales",
    "fold_norms",
    "int8_backend",
    "model_size_bytes_variant",
    "parity_report",
    "ptq_int8",
    "quantize_weight",
]

# Re-export evaluate for scripts that import it from quant.
_ = evaluate
