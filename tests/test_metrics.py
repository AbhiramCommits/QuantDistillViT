"""Metric tests against hand-computed examples."""

from __future__ import annotations

import torch

from quantdistillvit.metrics import (
    binary_f1,
    cls_top1,
    per_task_regression,
    pixel_acc,
    seg_miou,
)


def test_pixel_accuracy_and_miou_hand_computed():
    pred = torch.tensor([[0, 1], [2, 0]])
    target = torch.tensor([[0, 0], [2, 1]])
    # Two correct out of four.
    assert pixel_acc(pred, target) == 0.5
    # class 0: intersection 1, union 3 -> 1/3
    # class 1: intersection 0, union 2 -> 0.0
    # class 2: intersection 1, union 1 -> 1.0
    assert abs(seg_miou(pred, target, 3) - 4.0 / 9.0) < 1e-9


def test_binary_f1_hand_computed():
    pred = torch.tensor([0, 1, 1, 0])
    target = torch.tensor([0, 1, 0, 1])
    # tp=1, fp=1, fn=1 -> precision=recall=0.5 -> F1=0.5
    assert abs(binary_f1(pred, target) - 0.5) < 1e-9


def test_top1_hand_computed():
    pred = torch.tensor([3, 1, 2, 0])
    target = torch.tensor([3, 1, 0, 0])
    assert cls_top1(pred, target) == 0.75


def test_per_task_regression_signs():
    base = {"seg_miou": 0.5, "cls_top1": 0.4, "binary_f1": 0.9, "multi_task_score": 0.6}
    cand = {"seg_miou": 0.4, "cls_top1": 0.5, "binary_f1": 0.8, "multi_task_score": 0.57}
    delta = per_task_regression(base, cand)
    assert delta["delta_seg_miou"] < 0
    assert delta["delta_cls_top1"] > 0
    assert abs(delta["delta_binary_f1"] + 0.1) < 1e-9
