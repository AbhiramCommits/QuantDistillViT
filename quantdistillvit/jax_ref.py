"""Flax reference implementation used for cross-framework numerical parity.

The module mirrors :class:`quantdistillvit.model.MultiTaskViT` operation for
operation (pre-LN blocks, explicit attention, exact GELU, bilinear 8->64
upsampling) and can consume the per-channel scales exported by
``quantdistillvit.quant.quantize_weight``.
"""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from flax import linen as nn

jax.config.update("jax_default_matmul_precision", "float32")


def resize_bilinear(x: jnp.ndarray, out_h: int, out_w: int) -> jnp.ndarray:
    """PyTorch-compatible bilinear resize for ``[B,H,W,C]`` (align_corners=False)."""

    def coords(out_size: int, in_size: int):
        """PyTorch half-pixel source coordinates and interpolation weights."""
        src = (jnp.arange(out_size, dtype=jnp.float32) + 0.5) * in_size / out_size - 0.5
        src = jnp.clip(src, 0.0, float(in_size - 1))
        lo = jnp.floor(src).astype(jnp.int32)
        hi = jnp.minimum(lo + 1, in_size - 1)
        weight = src - lo.astype(jnp.float32)
        return lo, hi, weight

    y0, y1, wy = coords(out_h, x.shape[1])
    x0, x1, wx = coords(out_w, x.shape[2])
    top = jnp.take(jnp.take(x, y0, axis=1), x0, axis=2) * (1.0 - wx)[None, None, :, None]
    top = top + jnp.take(jnp.take(x, y0, axis=1), x1, axis=2) * wx[None, None, :, None]
    bottom = jnp.take(jnp.take(x, y1, axis=1), x0, axis=2) * (1.0 - wx)[None, None, :, None]
    bottom = bottom + jnp.take(jnp.take(x, y1, axis=1), x1, axis=2) * wx[None, None, :, None]
    return top * (1.0 - wy)[None, :, None, None] + bottom * wy[None, :, None, None]


class FlaxPatchEmbed(nn.Module):
    """Conv patch embedding (the PyTorch BN is folded before conversion)."""

    dim: int
    patch: int

    @nn.compact
    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        x = nn.Conv(
            features=self.dim,
            kernel_size=(self.patch, self.patch),
            strides=(self.patch, self.patch),
            padding="VALID",
            use_bias=True,
            name="conv",
        )(x)
        batch, height, width, channels = x.shape
        return x.reshape(batch, height * width, channels)


class FlaxBlock(nn.Module):
    """Pre-LN Transformer block with explicit attention."""

    dim: int
    heads: int
    mlp_ratio: float = 4.0

    @nn.compact
    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        batch, tokens, _ = x.shape
        head_dim = self.dim // self.heads
        h = nn.LayerNorm(epsilon=1e-5, name="norm1")(x)
        qkv = nn.Dense(3 * self.dim, name="qkv")(h)
        qkv = qkv.reshape(batch, tokens, 3, self.heads, head_dim).transpose(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = jax.nn.softmax(jnp.matmul(q, k.transpose(0, 1, 3, 2)) / jnp.sqrt(head_dim), axis=-1)
        out = jnp.matmul(attn, v).transpose(0, 2, 1, 3).reshape(batch, tokens, self.dim)
        x = x + nn.Dense(self.dim, name="proj")(out)
        h = nn.LayerNorm(epsilon=1e-5, name="norm2")(x)
        h = nn.Dense(int(self.dim * self.mlp_ratio), name="fc1")(h)
        h = jax.nn.gelu(h, approximate=False)
        x = x + nn.Dense(self.dim, name="fc2")(h)
        return x


class MultiTaskViTFlax(nn.Module):
    """Flax mirror of :class:`quantdistillvit.model.MultiTaskViT`."""

    dim: int = 192
    depth: int = 6
    heads: int = 3
    patch: int = 8
    img_size: int = 64
    num_classes: int = 37
    seg_classes: int = 3
    mlp_ratio: float = 4.0

    @nn.compact
    def __call__(self, image: jnp.ndarray):
        grid = self.img_size // self.patch
        x = FlaxPatchEmbed(self.dim, self.patch, name="patch_embed")(image)
        pos = self.param("pos_embed", nn.initializers.zeros, (1, grid * grid, self.dim))
        x = x + pos
        for index in range(self.depth):
            x = FlaxBlock(self.dim, self.heads, self.mlp_ratio, name=f"block_{index}")(x)
        x = nn.LayerNorm(epsilon=1e-5, name="norm")(x)
        seg = nn.Dense(self.seg_classes, name="seg_fc")(x)
        seg = seg.reshape(image.shape[0], grid, grid, self.seg_classes)
        seg = resize_bilinear(seg, self.img_size, self.img_size).transpose(0, 3, 1, 2)
        pooled = jnp.mean(x, axis=1)
        cls = nn.Dense(self.num_classes, name="cls_fc")(pooled)
        binary = nn.Dense(2, name="bin_fc")(pooled)
        return seg, cls, binary


def _dense(pt_weight: np.ndarray, pt_bias: np.ndarray) -> dict[str, np.ndarray]:
    return {"kernel": pt_weight.T.astype(np.float32), "bias": pt_bias.astype(np.float32)}


def _norm(pt_weight: np.ndarray, pt_bias: np.ndarray) -> dict[str, np.ndarray]:
    return {"scale": pt_weight.astype(np.float32), "bias": pt_bias.astype(np.float32)}


def _quantize_kernel(kernel: np.ndarray, scale: np.ndarray, bits: int = 4) -> np.ndarray:
    """Apply per-output-channel symmetric fake-quant along the last axis."""
    qmax = 2 ** (bits - 1) - 1
    shape = [1] * kernel.ndim
    shape[-1] = scale.size
    scale = scale.reshape(shape).astype(np.float32)
    quantized = np.clip(np.round(kernel / scale), -qmax, qmax)
    return (quantized * scale).astype(np.float32)


def convert_state_dict(
    state_dict: dict[str, Any],
    cfg,
    scales: dict[str, np.ndarray] | None = None,
) -> dict[str, Any]:
    """Convert a PyTorch state dict (folded model) to Flax parameters.

    Args:
        state_dict: PyTorch ``state_dict`` from a folded model.
        cfg: Config describing dim/depth/heads/classes.
        scales: Optional ``{module_name: per-output-channel scale}`` from
            ``quantize_weight``.  When given, every kernel is fake-quantized at
            INT4 with exactly those scales.
    """
    get = lambda key: state_dict[key].detach().cpu().numpy()  # noqa: E731
    params: dict[str, Any] = {
        "patch_embed": {
            "conv": {
                "kernel": np.transpose(get("patch_embed.conv.weight"), (2, 3, 1, 0)).astype(np.float32),
                "bias": get("patch_embed.conv.bias").astype(np.float32),
            }
        },
        "pos_embed": get("pos_embed").astype(np.float32),
    }
    modules = {
        "patch_embed.conv": params["patch_embed"]["conv"]["kernel"],
    }
    for index in range(cfg.depth):
        prefix = f"blocks.{index}"
        block = {
            "norm1": _norm(get(f"{prefix}.norm1.weight"), get(f"{prefix}.norm1.bias")),
            "qkv": _dense(get(f"{prefix}.qkv.weight"), get(f"{prefix}.qkv.bias")),
            "proj": _dense(get(f"{prefix}.proj.weight"), get(f"{prefix}.proj.bias")),
            "norm2": _norm(get(f"{prefix}.norm2.weight"), get(f"{prefix}.norm2.bias")),
            "fc1": _dense(get(f"{prefix}.fc1.weight"), get(f"{prefix}.fc1.bias")),
            "fc2": _dense(get(f"{prefix}.fc2.weight"), get(f"{prefix}.fc2.bias")),
        }
        params[f"block_{index}"] = block
        modules[f"{prefix}.qkv"] = block["qkv"]["kernel"]
        modules[f"{prefix}.proj"] = block["proj"]["kernel"]
        modules[f"{prefix}.fc1"] = block["fc1"]["kernel"]
        modules[f"{prefix}.fc2"] = block["fc2"]["kernel"]
    params["norm"] = _norm(get("norm.weight"), get("norm.bias"))
    params["seg_fc"] = _dense(get("seg_head.fc.weight"), get("seg_head.fc.bias"))
    params["cls_fc"] = _dense(get("cls_head.fc.weight"), get("cls_head.fc.bias"))
    params["bin_fc"] = _dense(get("bin_head.fc.weight"), get("bin_head.fc.bias"))
    modules["seg_head.fc"] = params["seg_fc"]["kernel"]
    modules["cls_head.fc"] = params["cls_fc"]["kernel"]
    modules["bin_head.fc"] = params["bin_fc"]["kernel"]
    if scales is not None:
        for name, kernel in modules.items():
            key = name.replace(".", "/")
            if key not in scales:
                raise KeyError(f"missing exported scale for {name} ({key})")
            modules[name][...] = _quantize_kernel(kernel, scales[key], bits=4)
    return {"params": params}


def apply_model(
    params: dict[str, Any], images_nhwc: np.ndarray, cfg
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run the Flax model and return NumPy ``(seg, cls, binary)`` logits."""
    model = MultiTaskViTFlax(
        dim=cfg.dim,
        depth=cfg.depth,
        heads=cfg.heads,
        patch=cfg.patch,
        img_size=cfg.img_size,
        num_classes=cfg.num_classes,
        seg_classes=cfg.seg_classes,
        mlp_ratio=cfg.mlp_ratio,
    )
    seg, cls, binary = model.apply(params, jnp.asarray(images_nhwc, dtype=jnp.float32))
    return np.asarray(seg), np.asarray(cls), np.asarray(binary)
