"""Distillation loss tests."""

from __future__ import annotations

import torch

from quantdistillvit.config import Config
from quantdistillvit.distill import (
    FeatureMatchingLoss,
    LogitKDLoss,
    make_criterion,
)


def test_feature_matching_zero_for_identical_features():
    loss = FeatureMatchingLoss(32, 32, n_student_blocks=4, n_teacher_blocks=4)
    hidden = [torch.randn(2, 16, 32) for _ in range(4)]
    value = loss(hidden, [h.clone() for h in hidden])
    assert value.item() == 0.0
    assert loss.block_mapping() == [0, 1, 2, 3]


def test_feature_mapping_rounding():
    loss = FeatureMatchingLoss(16, 24, n_student_blocks=4, n_teacher_blocks=6)
    assert loss.block_mapping() == [0, 2, 3, 4]


def test_kd_decreases_as_student_approaches_teacher():
    torch.manual_seed(0)
    kd = LogitKDLoss(temperature=2.0)
    teacher = {
        "seg": torch.randn(2, 3, 8, 8),
        "cls": torch.randn(2, 7),
        "binary": torch.randn(2, 2),
    }
    far = {key: torch.randn_like(value) for key, value in teacher.items()}
    near = {key: 0.9 * value + 0.1 * teacher[key] for key, value in far.items()}
    far_loss, far_parts = kd(far, teacher)
    near_loss, _ = kd(near, teacher)
    assert near_loss.item() < far_loss.item()
    assert set(far_parts) == {"loss_kd_seg", "loss_kd_cls", "loss_kd_bin"}


def test_dual_loss_component_keys():
    torch.manual_seed(1)
    cfg = Config(dim=32, depth=2, heads=2, img_size=16, patch=4, num_classes=5)
    criterion = make_criterion(
        cfg,
        student_dim=32,
        teacher_dim=32,
        n_student_blocks=2,
        n_teacher_blocks=2,
        use_feature=True,
        use_logit=True,
    )
    student = {
        "seg": torch.randn(2, 3, 16, 16),
        "cls": torch.randn(2, 5),
        "binary": torch.randn(2, 2),
    }
    teacher = {key: value.detach().clone() for key, value in student.items()}
    hidden = [torch.randn(2, 16, 32) for _ in range(2)]
    batch = {
        "seg": torch.randint(0, 3, (2, 16, 16)),
        "cls": torch.randint(0, 5, (2,)),
        "binary": torch.randint(0, 2, (2,)),
    }
    total, parts = criterion(student, hidden, teacher, hidden, batch)
    assert total.ndim == 0 and torch.isfinite(total)
    for key in ("loss", "loss_task", "loss_feat", "loss_kd", "loss_seg", "loss_cls", "loss_bin"):
        assert key in parts
    assert parts["loss_feat"] == 0.0
