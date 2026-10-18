"""Quantization and folding numerical tests."""

from __future__ import annotations

import copy

import torch

from quantdistillvit.config import Config
from quantdistillvit.model import MultiTaskViT
from quantdistillvit.quant import (
    apply_weight_only_quant,
    fold_norms,
    model_size_bytes_variant,
    quantize_weight,
)


def test_round_trip_error_increases_at_four_bits():
    torch.manual_seed(0)
    weight = torch.randn(64, 32)
    deq8, scale8 = quantize_weight(weight, 8, "per_channel_symmetric")
    deq4, scale4 = quantize_weight(weight, 4, "per_channel_symmetric")
    err8 = (weight - deq8).abs().mean().item()
    err4 = (weight - deq4).abs().mean().item()
    assert err4 > err8
    assert deq8.shape == weight.shape and deq4.shape == weight.shape
    assert scale8.numel() == 64 and scale4.numel() == 64


def test_per_channel_beats_per_tensor_on_skewed_weights():
    torch.manual_seed(1)
    weight = torch.randn(16, 32) * torch.linspace(0.01, 10.0, 16).unsqueeze(1)
    per_tensor, _ = quantize_weight(weight, 4, "per_tensor_symmetric")
    per_channel, _ = quantize_weight(weight, 4, "per_channel_symmetric")
    err_tensor = (weight - per_tensor).abs().mean().item()
    err_channel = (weight - per_channel).abs().mean().item()
    assert err_channel <= err_tensor * 1.001


def test_affine_schemes_are_finite():
    weight = torch.randn(8, 8) * 3.0 + 1.0
    for scheme in ("per_tensor_affine", "per_channel_affine"):
        deq, scale = quantize_weight(weight, 4, scheme)
        assert torch.isfinite(deq).all()
        assert torch.isfinite(scale).all()


def test_fold_norms_parity_below_tolerance():
    torch.manual_seed(3)
    cfg = Config(dim=48, depth=2, heads=3)
    model = MultiTaskViT(cfg).eval()
    folded = fold_norms(model)
    images = torch.randn(3, 3, 64, 64)
    with torch.no_grad():
        ref = model(images)
        cand = folded(images)
    max_err = max((ref[key] - cand[key]).abs().max().item() for key in ref)
    assert max_err < 1e-3
    assert not isinstance(folded.patch_embed.bn, torch.nn.BatchNorm2d)


def test_weight_only_quant_sizes_and_finiteness():
    cfg = Config(dim=48, depth=2, heads=3)
    model = MultiTaskViT(cfg).eval()
    int4 = apply_weight_only_quant(copy.deepcopy(model), 4, "per_channel_symmetric")
    fp32_bytes = model_size_bytes_variant(model)
    int4_bytes = model_size_bytes_variant(int4, bits=4)
    assert int4_bytes < fp32_bytes
    with torch.no_grad():
        out = int4(torch.randn(2, 3, 64, 64))
    assert all(torch.isfinite(value).all() for value in out.values())
