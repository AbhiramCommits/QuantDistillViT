"""Latency/throughput benchmarking and ONNX export/quantization helpers."""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from .utils import ensure_dir, sync_device

LOGGER = logging.getLogger(__name__)


def percentile(values: list[float] | np.ndarray, q: float) -> float:
    """Linear-interpolated percentile (NumPy convention)."""
    return float(np.percentile(np.asarray(values, dtype=np.float64), q))


def timing_stats(times_ms: list[float] | np.ndarray) -> dict[str, float]:
    """p50/p95/p99, mean and standard deviation of millisecond timings."""
    arr = np.asarray(times_ms, dtype=np.float64)
    return {
        "p50_ms": percentile(arr, 50),
        "p95_ms": percentile(arr, 95),
        "p99_ms": percentile(arr, 99),
        "mean_ms": float(arr.mean()),
        "std_ms": float(arr.std(ddof=0)),
        "min_ms": float(arr.min()),
        "max_ms": float(arr.max()),
        "n": int(arr.size),
    }


def benchmark_callable(
    fn: Callable[[torch.Tensor], Any],
    warmup: int = 20,
    iters: int = 200,
    batch_size: int = 8,
    batch_iters: int = 20,
    device: str = "cpu",
    seed: int = 42,
) -> dict[str, Any]:
    """Time single-image calls and a batched throughput loop.

    Args:
        fn: Callable taking a ``[B,3,64,64]`` tensor.
        warmup: Warmup single-image iterations (not timed).
        iters: Timed single-image iterations.
        batch_size: Batch size for the throughput measurement.
        batch_iters: Number of timed batches.
        device: Torch device string.
        seed: RNG seed for the fixed input tensors.
    """
    generator = torch.Generator().manual_seed(seed)
    single = torch.randn(1, 3, 64, 64, generator=generator).to(device)
    batch = torch.randn(batch_size, 3, 64, 64, generator=generator).to(device)
    with torch.no_grad():
        for _ in range(warmup):
            fn(single)
        sync_device(device)
        times: list[float] = []
        for _ in range(iters):
            start = time.perf_counter()
            fn(single)
            sync_device(device)
            times.append((time.perf_counter() - start) * 1000.0)
        for _ in range(3):
            fn(batch)
        sync_device(device)
        batch_times: list[float] = []
        for _ in range(batch_iters):
            start = time.perf_counter()
            fn(batch)
            sync_device(device)
            batch_times.append(time.perf_counter() - start)
    stats = timing_stats(times)
    total_images = batch_size * batch_iters
    stats["batch_size"] = batch_size
    stats["img_per_s"] = float(total_images / max(1e-9, sum(batch_times)))
    stats["batch_p50_ms"] = float(np.median(batch_times) * 1000.0)
    return stats


class OutputTuple(nn.Module):
    """ONNX-friendly wrapper returning an ordered tuple instead of a dict."""

    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(self, image: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return ``(seg, cls, binary)`` logits in a fixed ONNX output order."""
        out = self.model(image)
        return out["seg"], out["cls"], out["binary"]


def export_onnx(model: nn.Module, path: str | Path, img_size: int = 64) -> Path:
    """Export a model to ONNX with a dynamic batch axis."""
    path = Path(path)
    ensure_dir(path.parent)
    wrapper = OutputTuple(model.eval())
    dummy = torch.randn(1, 3, img_size, img_size)
    torch.onnx.export(
        wrapper,
        dummy,
        str(path),
        input_names=["image"],
        output_names=["seg", "cls", "binary"],
        dynamic_axes={
            "image": {0: "batch"},
            "seg": {0: "batch"},
            "cls": {0: "batch"},
            "binary": {0: "batch"},
        },
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )
    LOGGER.info("exported ONNX model to %s (%.3f MB)", path, path.stat().st_size / 1e6)
    return path


def onnx_input_name(path: str | Path) -> str:
    """Read the first input name from an ONNX file."""
    import onnx

    model = onnx.load(str(path))
    return model.graph.input[0].name


class LoaderCalibrationReader:
    """ONNX Runtime calibration reader backed by the project's dataloader."""

    def __init__(self, loader, input_name: str, n_batches: int = 8) -> None:
        self.samples: list[dict[str, np.ndarray]] = []
        for index, batch in enumerate(loader):
            if index >= n_batches:
                break
            images = batch["image"].numpy()
            for image in images:
                self.samples.append({input_name: image[None, ...].astype(np.float32)})
        self.index = 0

    def get_next(self) -> dict[str, np.ndarray] | None:
        """Return the next calibration sample, or ``None`` when exhausted."""
        if self.index >= len(self.samples):
            return None
        sample = self.samples[self.index]
        self.index += 1
        return sample


def quantize_onnx_int8(
    input_path: str | Path,
    output_path: str | Path,
    calibration_loader,
    n_batches: int = 8,
    symmetric: bool = False,
) -> Path:
    """Static QDQ INT8 quantization via onnxruntime.quantization.

    ``symmetric`` gives signed activations with zero point 0, leaves biases in FP32 and
    quantizes only layers with weights, which is the form TensorRT accepts.
    """
    from onnxruntime.quantization import (
        CalibrationDataReader,
        QuantFormat,
        QuantType,
        quantize_static,
    )
    from onnxruntime.quantization.shape_inference import quant_pre_process

    input_path = Path(input_path)
    output_path = Path(output_path)
    ensure_dir(output_path.parent)
    preprocessed = output_path.with_name(output_path.stem + "_pre.onnx")
    quant_pre_process(str(input_path), str(preprocessed), skip_symbolic_shape=False)
    reader: CalibrationDataReader = LoaderCalibrationReader(
        calibration_loader, onnx_input_name(input_path), n_batches=n_batches
    )
    quantize_static(
        str(preprocessed),
        str(output_path),
        reader,
        quant_format=QuantFormat.QDQ,
        per_channel=True,
        activation_type=QuantType.QInt8 if symmetric else QuantType.QUInt8,
        weight_type=QuantType.QInt8,
        op_types_to_quantize=["Conv", "MatMul", "Gemm"] if symmetric else None,
        extra_options={"ActivationSymmetric": symmetric, "QuantizeBias": not symmetric},
    )
    LOGGER.info("quantized ONNX model to %s (%.3f MB)", output_path, output_path.stat().st_size / 1e6)
    return output_path


def quantize_onnx_int4(
    input_path: str | Path, output_path: str | Path, block_size: int = 32
) -> Path:
    """Store MatMul weights as packed INT4 (ONNX Runtime ``MatMulNBits`` kernels).

    The kernels take FP32 activations. Convolution and Gemm weights stay FP32 because ONNX
    Runtime has no 4-bit kernel for them.
    """
    import onnx
    from onnxruntime.quantization.matmul_nbits_quantizer import MatMulNBitsQuantizer

    quantizer = MatMulNBitsQuantizer(
        onnx.load(str(input_path)), block_size=block_size, is_symmetric=True, accuracy_level=4
    )
    quantizer.process()
    quantizer.model.save_model_to_file(str(output_path))
    return Path(output_path)


class OnnxModel(nn.Module):
    """Run an ONNX Runtime session through the PyTorch evaluation code."""

    def __init__(self, session) -> None:
        super().__init__()
        self.session = session
        self.input_name = session.get_inputs()[0].name

    def forward(self, image: torch.Tensor) -> dict[str, torch.Tensor]:
        """Return the three heads' logits."""
        outputs = self.session.run(None, {self.input_name: image.cpu().numpy()})
        return dict(zip(("seg", "cls", "binary"), map(torch.from_numpy, outputs), strict=True))


def make_onnx_session(path: str | Path, threads: int = 0):
    """Create a CPU ONNX Runtime inference session."""
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    if threads > 0:
        options.intra_op_num_threads = threads
    providers = ["CPUExecutionProvider"]
    return ort.InferenceSession(str(path), sess_options=options, providers=providers)


def benchmark_onnx(
    session,
    warmup: int = 20,
    iters: int = 200,
    batch_size: int = 8,
    batch_iters: int = 20,
    seed: int = 42,
) -> dict[str, Any]:
    """Benchmark an ONNX Runtime session with the same protocol as PyTorch."""
    input_name = session.get_inputs()[0].name
    generator = torch.Generator().manual_seed(seed)
    single = torch.randn(1, 3, 64, 64, generator=generator).numpy().astype(np.float32)
    batch = torch.randn(batch_size, 3, 64, 64, generator=generator).numpy().astype(np.float32)

    def run(array: np.ndarray) -> None:
        """Run one inference with the named input tensor."""
        session.run(None, {input_name: array})

    for _ in range(warmup):
        run(single)
    times = []
    for _ in range(iters):
        start = time.perf_counter()
        run(single)
        times.append((time.perf_counter() - start) * 1000.0)
    for _ in range(3):
        run(batch)
    batch_times = []
    for _ in range(batch_iters):
        start = time.perf_counter()
        run(batch)
        batch_times.append(time.perf_counter() - start)
    stats = timing_stats(times)
    stats["batch_size"] = batch_size
    stats["img_per_s"] = float(batch_size * batch_iters / max(1e-9, sum(batch_times)))
    stats["batch_p50_ms"] = float(np.median(batch_times) * 1000.0)
    return stats
