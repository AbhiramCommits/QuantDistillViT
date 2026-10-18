"""Model shape, FX traceability and capacity tests."""

from __future__ import annotations

import torch
from torch.fx import symbolic_trace

from quantdistillvit.config import Config
from quantdistillvit.model import MultiTaskViT, student_cfg, teacher_cfg


def _cfg(**overrides) -> Config:
    cfg = Config(dim=48, depth=2, heads=3, img_size=64, patch=8, num_classes=37)
    return cfg.with_overrides(**overrides)


def test_forward_shapes():
    model = MultiTaskViT(_cfg()).eval()
    out = model(torch.randn(2, 3, 64, 64))
    assert out["seg"].shape == (2, 3, 64, 64)
    assert out["cls"].shape == (2, 37)
    assert out["binary"].shape == (2, 2)


def test_hidden_states_and_fx_trace():
    model = MultiTaskViT(_cfg(depth=3)).eval()
    tokens, hidden = model.forward_features(torch.randn(2, 3, 64, 64), return_hidden=True)
    assert tokens.shape == (2, 64, 48)
    assert len(hidden) == 3
    traced = symbolic_trace(model)
    assert len(list(traced.graph.nodes)) > 10
    out = traced(torch.randn(1, 3, 64, 64))
    assert set(out) == {"seg", "cls", "binary"}


def test_teacher_student_capacity():
    teacher = MultiTaskViT(teacher_cfg(Config()))
    student = MultiTaskViT(student_cfg(Config()))
    teacher_params = sum(p.numel() for p in teacher.parameters())
    student_params = sum(p.numel() for p in student.parameters())
    assert teacher_params > student_params
    assert student.cfg.dim == 96 and student.cfg.depth == 4
    assert teacher.cfg.dim == 192 and teacher.cfg.depth == 6
