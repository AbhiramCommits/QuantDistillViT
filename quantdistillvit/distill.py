"""Dual-level distillation: hidden-state feature matching + per-head logit KD."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import Config
from .train import multitask_loss


class FeatureMatchingLoss(nn.Module):
    """Match student block hidden states to teacher blocks after a linear projection.

    Student block ``i`` is matched to teacher block ``round(i * Nt / Ns)``.
    Features are L2-normalised along the channel dimension before the MSE, which
    keeps the loss scale independent of activation magnitude.  The projections
    are initialised to identity when widths match, so the loss is exactly zero
    for identical features at initialisation.
    """

    def __init__(
        self, student_dim: int, teacher_dim: int, n_student_blocks: int, n_teacher_blocks: int
    ) -> None:
        super().__init__()
        if n_student_blocks < 1 or n_teacher_blocks < 1:
            raise ValueError("block counts must be positive")
        self.n_student = n_student_blocks
        self.n_teacher = n_teacher_blocks
        self.mapping = [
            min(n_teacher_blocks - 1, int(round(i * n_teacher_blocks / n_student_blocks)))
            for i in range(n_student_blocks)
        ]
        self.projections = nn.ModuleList(
            [nn.Linear(student_dim, teacher_dim) for _ in range(n_student_blocks)]
        )
        if student_dim == teacher_dim:
            with torch.no_grad():
                for projection in self.projections:
                    projection.weight.copy_(torch.eye(teacher_dim))
                    projection.bias.zero_()

    def forward(
        self, student_hidden: list[torch.Tensor], teacher_hidden: list[torch.Tensor]
    ) -> torch.Tensor:
        """Mean MSE between projected student features and mapped teacher features."""
        if len(student_hidden) != self.n_student:
            raise ValueError(f"expected {self.n_student} student blocks, got {len(student_hidden)}")
        losses = []
        for index, projection in enumerate(self.projections):
            student = F.normalize(projection(student_hidden[index]), dim=-1)
            teacher = F.normalize(teacher_hidden[self.mapping[index]].detach(), dim=-1)
            losses.append(F.mse_loss(student, teacher))
        return torch.stack(losses).mean()

    def block_mapping(self) -> list[int]:
        """Student -> teacher block index mapping."""
        return list(self.mapping)


class LogitKDLoss(nn.Module):
    """Temperature-scaled KL distillation for classification and dense heads."""

    def __init__(
        self,
        temperature: float = 3.0,
        seg_weight: float = 0.5,
        cls_weight: float = 1.0,
        bin_weight: float = 0.5,
    ) -> None:
        super().__init__()
        self.temperature = float(temperature)
        self.seg_weight = float(seg_weight)
        self.cls_weight = float(cls_weight)
        self.bin_weight = float(bin_weight)

    def _kl(self, student: torch.Tensor, teacher: torch.Tensor, dim: int) -> torch.Tensor:
        temp = self.temperature
        log_prob = F.log_softmax(student / temp, dim=dim)
        target = F.softmax(teacher.detach() / temp, dim=dim)
        # Mean over pixels/classes, summed over the class dimension, batch-meaned.
        kl = F.kl_div(log_prob, target, reduction="none")
        if dim == 1 and student.ndim > 2:
            # Dense head: [B, C, H, W] -> mean over batch and pixels.
            return kl.sum(dim=1).mean()
        return kl.sum(dim=dim).mean()

    def forward(
        self,
        student_out: dict[str, torch.Tensor],
        teacher_out: dict[str, torch.Tensor],
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Return weighted total KD loss and per-head components."""
        scale = self.temperature**2
        seg = self._kl(student_out["seg"], teacher_out["seg"], dim=1) * scale
        cls = self._kl(student_out["cls"], teacher_out["cls"], dim=1) * scale
        binary = self._kl(student_out["binary"], teacher_out["binary"], dim=1) * scale
        total = self.seg_weight * seg + self.cls_weight * cls + self.bin_weight * binary
        return total, {
            "loss_kd_seg": float(seg.detach()),
            "loss_kd_cls": float(cls.detach()),
            "loss_kd_bin": float(binary.detach()),
        }


class DualDistillLoss(nn.Module):
    """Task loss + feature matching + logit KD, with per-term weights.

    Args:
        task_w: Multiplier on the task cross-entropy.
        feat_w: Multiplier on :class:`FeatureMatchingLoss`.
        kd_w: Multiplier on :class:`LogitKDLoss`.
        T: Distillation temperature.
        student_dim/teacher_dim: Channel widths for the projection layers.
        n_student_blocks/n_teacher_blocks: Depth used by the block mapping.
        cfg: Supplies task weights and KD head weights.  Defaults are used if
            omitted.
    """

    def __init__(
        self,
        task_w: float = 1.0,
        feat_w: float = 0.5,
        kd_w: float = 1.0,
        T: float = 3.0,
        student_dim: int = 96,
        teacher_dim: int = 192,
        n_student_blocks: int = 4,
        n_teacher_blocks: int = 6,
        cfg: Config | None = None,
    ) -> None:
        super().__init__()
        cfg = cfg or Config()
        self.task_w = float(task_w)
        self.feat_w = float(feat_w)
        self.kd_w = float(kd_w)
        self.cfg = cfg
        self.feature = FeatureMatchingLoss(
            student_dim, teacher_dim, n_student_blocks, n_teacher_blocks
        )
        self.logit = LogitKDLoss(
            temperature=T,
            seg_weight=cfg.kd_seg_w,
            cls_weight=cfg.kd_cls_w,
            bin_weight=cfg.kd_bin_w,
        )

    def forward(
        self,
        student_out: dict[str, torch.Tensor],
        student_hidden: list[torch.Tensor],
        teacher_out: dict[str, torch.Tensor],
        teacher_hidden: list[torch.Tensor],
        batch: dict[str, torch.Tensor],
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Compute the combined loss and a flat component dictionary."""
        task, task_components = multitask_loss(student_out, batch, self.cfg)
        feat = self.feature(student_hidden, teacher_hidden)
        kd, kd_components = self.logit(student_out, teacher_out)
        total = self.task_w * task + self.feat_w * feat + self.kd_w * kd
        components = {
            "loss": float(total.detach()),
            "loss_task": float(task.detach()),
            "loss_feat": float(feat.detach()),
            "loss_kd": float(kd.detach()),
        }
        components.update(task_components)
        components.update(kd_components)
        return total, components


def make_criterion(
    cfg: Config,
    student_dim: int,
    teacher_dim: int,
    n_student_blocks: int,
    n_teacher_blocks: int,
    use_feature: bool,
    use_logit: bool,
    feat_weight: float | None = None,
    kd_weight: float | None = None,
) -> DualDistillLoss:
    """Convenience factory for ablation rows."""
    return DualDistillLoss(
        task_w=1.0,
        feat_w=(cfg.feat_w if feat_weight is None else feat_weight) if use_feature else 0.0,
        kd_w=(cfg.kd_w if kd_weight is None else kd_weight) if use_logit else 0.0,
        T=cfg.temperature,
        student_dim=student_dim,
        teacher_dim=teacher_dim,
        n_student_blocks=n_student_blocks,
        n_teacher_blocks=n_teacher_blocks,
        cfg=cfg,
    )
