"""Accuracy, latency, throughput and size of real low-precision kernels on a CUDA GPU.

PyTorch FP32/FP16, torchao INT4, bitsandbytes INT8/NF4 and TensorRT FP32/FP16/INT8. Every
accuracy is measured on the variant's own outputs over the full test split.

Needs TensorRT 10: version 11 has no FP16 flag.
"""

from __future__ import annotations

import argparse
import copy
import importlib.metadata
import io
import sys
import traceback
from pathlib import Path

import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from quantdistillvit.bench import (  # noqa: E402
    benchmark_callable,
    export_onnx,
    quantize_onnx_int8,
)
from quantdistillvit.config import load_config  # noqa: E402
from quantdistillvit.data import get_dataloaders  # noqa: E402
from quantdistillvit.metrics import evaluate  # noqa: E402
from quantdistillvit.quant import fold_norms  # noqa: E402
from quantdistillvit.train import load_checkpoint  # noqa: E402
from quantdistillvit.utils import checkpoint_dir, json_dump, set_seed  # noqa: E402

HEADS = ("seg", "cls", "binary")


class Cast(nn.Module):
    """Feed a half-precision model FP32 images and return FP32 logits."""

    def __init__(self, model: nn.Module, dtype: torch.dtype) -> None:
        super().__init__()
        self.model, self.dtype = model, dtype

    def forward(self, image: torch.Tensor) -> dict[str, torch.Tensor]:
        """Return FP32 logits."""
        return {k: v.float() for k, v in self.model(image.to(self.dtype)).items()}


class TensorRTModel(nn.Module):
    """A TensorRT engine built from an ONNX file and run on GPU tensors."""

    def __init__(self, onnx_path: Path, max_batch: int, img_size: int, fp16: bool) -> None:
        super().__init__()
        import tensorrt as trt

        logger = trt.Logger(trt.Logger.ERROR)
        builder = trt.Builder(logger)
        network = builder.create_network()
        parser = trt.OnnxParser(network, logger)
        if not parser.parse(onnx_path.read_bytes()):
            raise RuntimeError("; ".join(str(parser.get_error(i)) for i in range(parser.num_errors)))
        config = builder.create_builder_config()
        if fp16:
            config.set_flag(trt.BuilderFlag.FP16)
        profile = builder.create_optimization_profile()
        shape = (3, img_size, img_size)
        profile.set_shape("image", (1, *shape), (max_batch, *shape), (max_batch, *shape))
        config.add_optimization_profile(profile)
        plan = builder.build_serialized_network(network, config)
        if plan is None:
            raise RuntimeError("TensorRT engine build failed")
        self.plan = bytes(plan)
        self.engine = trt.Runtime(logger).deserialize_cuda_engine(self.plan)
        self.context = self.engine.create_execution_context()

    def forward(self, image: torch.Tensor) -> dict[str, torch.Tensor]:
        """Run the engine on a CUDA image batch."""
        image = image.contiguous()
        self.context.set_input_shape("image", tuple(image.shape))
        self.context.set_tensor_address("image", image.data_ptr())
        out = {}
        for name in HEADS:
            out[name] = torch.empty(tuple(self.context.get_tensor_shape(name)), device="cuda")
            self.context.set_tensor_address(name, out[name].data_ptr())
        stream = torch.cuda.current_stream()
        if not self.context.execute_async_v3(stream.cuda_stream):
            raise RuntimeError("TensorRT execution failed")
        stream.synchronize()
        return out


def torchao_int4(model: nn.Module) -> nn.Module:
    """Linear weights in torchao's INT4 format, activations in bfloat16.

    The tiled format also runs on GPUs older than Hopper. The default format does not.
    """
    from torchao.quantization import Int4WeightOnlyConfig, quantize_

    model = copy.deepcopy(model).cuda().to(torch.bfloat16)
    quantize_(
        model, Int4WeightOnlyConfig(group_size=32, int4_packing_format="tile_packed_to_4d")
    )
    return Cast(model, torch.bfloat16)


def bitsandbytes_model(model: nn.Module, bits: int) -> nn.Module:
    """Replace the Linear layers with bitsandbytes 8-bit or NF4 layers.

    The 8-bit kernel fails on a batch when the output size is not a multiple of 4. That is
    the case for the three output heads, so they stay in FP16 there.
    """
    import bitsandbytes as bnb

    model = copy.deepcopy(model).half()
    for name, module in list(model.named_modules()):
        if not isinstance(module, nn.Linear) or (bits == 8 and module.out_features % 4):
            continue
        size = (module.in_features, module.out_features, module.bias is not None)
        if bits == 4:
            layer = bnb.nn.Linear4bit(*size, compute_dtype=torch.float16, quant_type="nf4")
        else:
            layer = bnb.nn.Linear8bitLt(*size, has_fp16_weights=False)
        layer.load_state_dict(module.state_dict())
        parent, _, child = name.rpartition(".")
        setattr(model.get_submodule(parent), child, layer)
    return Cast(model.cuda(), torch.float16)


def stored_bytes(model: nn.Module) -> int:
    """Bytes of the serialized weights, or of the engine for TensorRT."""
    if isinstance(model, TensorRTModel):
        return len(model.plan)
    buffer = io.BytesIO()
    torch.save(model.state_dict(), buffer)
    return buffer.tell()


def version(package: str) -> str | None:
    """Installed version, or ``None``."""
    try:
        return importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        return None


def main() -> None:
    """Measure every variant for the student and the teacher."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--warmup", type=int, default=200)
    parser.add_argument("--iters", type=int, default=2000)
    parser.add_argument("--batch-iters", type=int, default=500)
    parser.add_argument("--out", default="results/gpu_latency.json")
    args = parser.parse_args()

    cfg = load_config(args.config, device="cuda", batch_size=args.batch_size)
    set_seed(cfg.seed)
    loaders = get_dataloaders(cfg)
    onnx_dir = Path("artifacts/onnx")
    payload = {
        "gpu": torch.cuda.get_device_name(0),
        "dataset_source": loaders["info"]["source"],
        "n_test": loaders["info"]["splits"]["test"],
        "seed": cfg.seed,
        "batch_size": args.batch_size,
        "iters": args.iters,
        "versions": {
            p: version(p) for p in ("torch", "torchao", "bitsandbytes", "tensorrt", "onnxruntime")
        },
        "models": {},
    }
    gpu = {"max_batch": args.batch_size, "img_size": cfg.img_size}
    for role in ("student", "teacher"):
        folded = fold_norms(load_checkpoint(checkpoint_dir() / f"{role}.pt")[0])
        fp32_onnx = export_onnx(folded, onnx_dir / f"{role}_fp32.onnx", cfg.img_size)
        int8_onnx = quantize_onnx_int8(
            fp32_onnx, onnx_dir / f"{role}_int8_symmetric.onnx", loaders["train"], symmetric=True
        )
        variants = {
            "pytorch_fp32": lambda m=folded: copy.deepcopy(m).cuda(),
            "pytorch_fp16": lambda m=folded: Cast(copy.deepcopy(m).cuda().half(), torch.float16),
            "torchao_int4": lambda m=folded: torchao_int4(m),
            "bitsandbytes_int8": lambda m=folded: bitsandbytes_model(m, 8),
            "bitsandbytes_nf4": lambda m=folded: bitsandbytes_model(m, 4),
            "tensorrt_fp32": lambda p=fp32_onnx: TensorRTModel(p, fp16=False, **gpu),
            "tensorrt_fp16": lambda p=fp32_onnx: TensorRTModel(p, fp16=True, **gpu),
            "tensorrt_int8": lambda p=int8_onnx: TensorRTModel(p, fp16=True, **gpu),
        }
        rows = {}
        for name, build in variants.items():
            try:
                model = build().eval()
                with torch.inference_mode():
                    metrics = evaluate(model, loaders["test"], "cuda")
                    stats = benchmark_callable(
                        model,
                        warmup=args.warmup,
                        iters=args.iters,
                        batch_size=args.batch_size,
                        batch_iters=args.batch_iters,
                        device="cuda",
                        seed=cfg.seed,
                    )
                rows[name] = {"metrics": metrics, "latency": stats, "size_bytes": stored_bytes(model)}
                print(
                    f"{role} {name}: score {metrics['multi_task_score']:.4f}, "
                    f"p50 {stats['p50_ms']:.3f} ms, {stats['img_per_s']:.0f} img/s, "
                    f"{rows[name]['size_bytes'] / 1e6:.3f} MB",
                    flush=True,
                )
            except Exception as error:
                traceback.print_exc()
                rows[name] = {"error": f"{type(error).__name__}: {error}"[:500]}
        payload["models"][role] = rows
        json_dump(payload, args.out)


if __name__ == "__main__":
    main()
