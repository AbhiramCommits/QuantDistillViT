"""LoRA initialisation, folding and zero-overhead structure tests."""

from __future__ import annotations

import copy

import torch

from quantdistillvit.config import Config
from quantdistillvit.lora import (
    assert_zero_overhead,
    fold_lora,
    freeze_base_enable_adapters,
    inject_lora,
    lora_param_count,
    model_signature,
    trainable_parameter_summary,
)
from quantdistillvit.model import MultiTaskViT
from quantdistillvit.quant import apply_weight_only_quant


def _base():
    torch.manual_seed(0)
    model = MultiTaskViT(Config(dim=48, depth=2, heads=3)).eval()
    return apply_weight_only_quant(model, 4, "per_channel_symmetric")


def test_lora_init_is_noop():
    base = _base()
    adapted = inject_lora(copy.deepcopy(base), r=2, alpha=4, base_bits=4)
    images = torch.randn(2, 3, 64, 64)
    with torch.no_grad():
        ref = base(images)
        cand = adapted(images)
    for key in ref:
        assert torch.allclose(ref[key], cand[key], atol=0.0, rtol=0.0)


def test_fold_matches_unfolded_and_structure():
    base = _base()
    adapted = inject_lora(copy.deepcopy(base), r=2, alpha=4, base_bits=4)
    with torch.no_grad():
        for name, param in adapted.named_parameters():
            if "lora_A" in name:
                param.normal_(0, 0.01)
            if "lora_B" in name:
                param.normal_(0, 0.01)
    freeze_base_enable_adapters(adapted)
    summary = trainable_parameter_summary(adapted)
    assert summary["trainable_params"] > 0
    assert lora_param_count(adapted) > 0
    folded = fold_lora(adapted)
    signature = assert_zero_overhead(folded, base)
    assert signature["structure_identical"]
    assert signature["params"] == model_signature(base)["params"]
    images = torch.randn(2, 3, 64, 64)
    with torch.no_grad():
        a = adapted(images)
        b = folded(images)
    max_err = max((a[key] - b[key]).abs().max().item() for key in a)
    assert max_err < 0.5
