"""Multi-task Vision Transformer used as teacher and student.

The model is deliberately written with plain tensor ops (no data-dependent
control flow) so that it is traceable by ``torch.fx`` and therefore compatible
with FX graph-mode post-training quantization and quantization-aware training.
"""

from __future__ import annotations

import dataclasses
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import Config


class PatchEmbed(nn.Module):
    """Conv patch embedding followed by BatchNorm (foldable into the conv)."""

    def __init__(self, cfg: Config) -> None:
        super().__init__()
        self.conv = nn.Conv2d(3, cfg.dim, kernel_size=cfg.patch, stride=cfg.patch)
        self.bn = nn.BatchNorm2d(cfg.dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return patch tokens of shape ``[B, N, dim]``."""
        x = self.bn(self.conv(x))
        return x.flatten(2).transpose(1, 2)


class TransformerBlock(nn.Module):
    """Pre-LN Transformer block with explicit scaled dot-product attention."""

    def __init__(self, cfg: Config) -> None:
        super().__init__()
        self.dim = cfg.dim
        self.heads = cfg.heads
        self.head_dim = cfg.dim // cfg.heads
        self.norm1 = nn.LayerNorm(cfg.dim)
        self.qkv = nn.Linear(cfg.dim, 3 * cfg.dim)
        self.proj = nn.Linear(cfg.dim, cfg.dim)
        self.norm2 = nn.LayerNorm(cfg.dim)
        hidden = int(cfg.dim * cfg.mlp_ratio)
        self.fc1 = nn.Linear(cfg.dim, hidden)
        self.fc2 = nn.Linear(hidden, cfg.dim)
        self.act = nn.GELU()
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply one pre-LN block to ``[B, N, dim]`` tokens."""
        b, n, _ = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).reshape(b, n, 3, self.heads, self.head_dim)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        attn = torch.softmax(torch.matmul(q, k.transpose(-2, -1)) / (self.head_dim**0.5), dim=-1)
        out = torch.matmul(attn, v).transpose(1, 2).reshape(b, n, self.dim)
        x = x + self.drop(self.proj(out))
        h = self.norm2(x)
        x = x + self.drop(self.fc2(self.drop(self.act(self.fc1(h)))))
        return x


class SegHead(nn.Module):
    """Linear token classifier followed by bilinear upsampling to image size."""

    def __init__(self, cfg: Config) -> None:
        super().__init__()
        self.grid = cfg.grid_size
        self.img_size = cfg.img_size
        self.fc = nn.Linear(cfg.dim, cfg.seg_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Map ``[B, N, dim]`` tokens to ``[B, seg_classes, H, W]`` logits."""
        b = x.shape[0]
        x = self.fc(x).transpose(1, 2).reshape(b, -1, self.grid, self.grid)
        return F.interpolate(x, size=(self.img_size, self.img_size), mode="bilinear", align_corners=False)


class PoolHead(nn.Module):
    """Mean-pool tokens then classify (used by the cls and binary heads)."""

    def __init__(self, dim: int, out_dim: int) -> None:
        super().__init__()
        self.fc = nn.Linear(dim, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return ``[B, out_dim]`` logits from mean-pooled tokens."""
        return self.fc(x.mean(dim=1))


class MultiTaskViT(nn.Module):
    """Shared-backbone ViT with segmentation, breed/scene and binary heads."""

    def __init__(self, cfg: Config) -> None:
        super().__init__()
        self.cfg = cfg
        self.patch_embed = PatchEmbed(cfg)
        self.pos_embed = nn.Parameter(torch.zeros(1, cfg.n_tokens, cfg.dim))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        self.blocks = nn.ModuleList([TransformerBlock(cfg) for _ in range(cfg.depth)])
        self.norm = nn.LayerNorm(cfg.dim)
        self.seg_head = SegHead(cfg)
        self.cls_head = PoolHead(cfg.dim, cfg.num_classes)
        self.bin_head = PoolHead(cfg.dim, 2)

    def forward_features(
        self, x: torch.Tensor, return_hidden: bool = True
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """Return final tokens and (optionally) every block's hidden states."""
        x = self.patch_embed(x) + self.pos_embed
        hidden: list[torch.Tensor] = []
        for block in self.blocks:
            x = block(x)
            if return_hidden:
                hidden.append(x)
        return x, hidden

    def head_forward(self, tokens: torch.Tensor) -> dict[str, torch.Tensor]:
        """Apply the final norm and all task heads to backbone tokens."""
        tokens = self.norm(tokens)
        return {
            "seg": self.seg_head(tokens),
            "cls": self.cls_head(tokens),
            "binary": self.bin_head(tokens),
        }

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        """Compute all task logits.

        Returns a dict with keys ``seg`` ``[B,3,64,64]``, ``cls``
        ``[B,num_classes]`` and ``binary`` ``[B,2]``.  Hidden states are
        available through :meth:`forward_features` for distillation.
        """
        tokens = self.forward_features(x, return_hidden=False)[0]
        return self.head_forward(tokens)

    def forward_with_hidden(
        self, x: torch.Tensor
    ) -> tuple[dict[str, torch.Tensor], list[torch.Tensor]]:
        """Single-pass forward returning both task logits and block hidden states."""
        tokens, hidden = self.forward_features(x, return_hidden=True)
        return self.head_forward(tokens), hidden

    def n_params(self) -> int:
        """Total number of parameters."""
        return sum(p.numel() for p in self.parameters())


def student_cfg(base: Config | None = None, **overrides: Any) -> Config:
    """Factory for the smaller student (dim=96, depth=4)."""
    cfg = dataclasses.replace(base or Config(), dim=96, depth=4, heads=3)
    return cfg.with_overrides(**overrides)


def teacher_cfg(base: Config | None = None, **overrides: Any) -> Config:
    """Factory for the FP32 teacher (dim=192, depth=6)."""
    cfg = dataclasses.replace(base or Config(), dim=192, depth=6, heads=3)
    return cfg.with_overrides(**overrides)


def build_model(cfg: Config) -> MultiTaskViT:
    """Build a :class:`MultiTaskViT` from ``cfg``."""
    return MultiTaskViT(cfg)
