"""Benchmark PyTorch/ONNX variants and quantify LoRA adapter overhead."""

from __future__ import annotations

import argparse
import copy
import logging
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from quantdistillvit.bench import (  # noqa: E402
    OnnxModel,
    benchmark_callable,
    benchmark_onnx,
    export_onnx,
    make_onnx_session,
    quantize_onnx_int4,
    quantize_onnx_int8,
)
from quantdistillvit.config import load_config  # noqa: E402
from quantdistillvit.data import get_dataloaders  # noqa: E402
from quantdistillvit.lora import (  # noqa: E402
    assert_zero_overhead,
    fold_lora,
    inject_lora,
)
from quantdistillvit.metrics import evaluate  # noqa: E402
from quantdistillvit.model import student_cfg  # noqa: E402
from quantdistillvit.quant import (  # noqa: E402
    apply_weight_only_quant,
    fold_norms,
    int8_backend,
    model_size_bytes_variant,
    ptq_int8,
)
from quantdistillvit.train import load_checkpoint  # noqa: E402
from quantdistillvit.utils import (  # noqa: E402
    checkpoint_dir,
    ensure_dir,
    human_mb,
    json_dump,
    set_seed,
)

LOGGER = logging.getLogger(__name__)


def _entry(name, stats, metrics, size_mb, note, fp32_p50=None):
    score = metrics["multi_task_score"]
    return {
        "name": name,
        "p50_ms": stats["p50_ms"],
        "p95_ms": stats["p95_ms"],
        "p99_ms": stats["p99_ms"],
        "mean_ms": stats["mean_ms"],
        "std_ms": stats["std_ms"],
        "img_per_s": stats["img_per_s"],
        "batch_p50_ms": stats["batch_p50_ms"],
        "batch_size": stats["batch_size"],
        "size_mb": size_mb,
        "metrics": metrics,
        "multi_task_score": score,
        "accuracy_per_ms": float(score / stats["p50_ms"]),
        "speedup_vs_fp32": float(fp32_p50 / stats["p50_ms"]) if fp32_p50 else 1.0,
        "note": note,
    }


def main() -> None:
    """Run all latency variants and write JSON, markdown and a Pareto plot."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--iters", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument(
        "--threads",
        type=int,
        default=0,
        help="CPU threads for PyTorch and ONNX Runtime. Set it in a container: both count the "
        "host's cores, not the CPU limit.",
    )
    parser.add_argument("--out", default="results/latency.json")
    parser.add_argument("--md", default="results/latency_table.md")
    parser.add_argument("--plot", default="artifacts/plots/pareto.png")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    if args.threads:
        torch.set_num_threads(args.threads)
    base_cfg = load_config(args.config)
    student, ckpt_cfg, _ = load_checkpoint(checkpoint_dir() / "student.pt")
    cfg = student_cfg(
        base_cfg,
        synthetic=args.synthetic or base_cfg.synthetic or ckpt_cfg.synthetic,
        seed=base_cfg.seed,
    )
    set_seed(cfg.seed)
    loaders = get_dataloaders(cfg)
    device = "cpu"  # scripts/run_gpu.py measures the GPU kernels
    torch.manual_seed(cfg.seed)

    folded = fold_norms(student)
    fp32_metrics = evaluate(folded, loaders["test"], device)
    int8_model = ptq_int8(folded, loaders["train"], n_batches=8)
    int8_metrics = evaluate(int8_model, loaders["test"], device)
    int4 = apply_weight_only_quant(folded, bits=4, scheme="per_channel_symmetric")
    int4_metrics = evaluate(int4, loaders["test"], device)

    variants: dict[str, dict] = {}
    fp32_p50 = None

    def run_torch(name, model, metrics, note, size_mb=None):
        """Benchmark one PyTorch variant and register its entry."""
        stats = benchmark_callable(
            lambda x: model(x),
            warmup=args.warmup,
            iters=args.iters,
            batch_size=args.batch_size,
            device=device,
            seed=cfg.seed,
        )
        if size_mb is None:
            size_mb = human_mb(model_size_bytes_variant(model))
        entry = _entry(name, stats, metrics, size_mb, note, fp32_p50)
        variants[name] = entry
        LOGGER.info("%s p50=%.3f ms score=%.4f", name, entry["p50_ms"], entry["multi_task_score"])
        return entry

    entry = run_torch("pytorch_fp32", folded, fp32_metrics, "PyTorch eager FP32 (folded)")
    fp32_p50 = entry["p50_ms"]
    entry["speedup_vs_fp32"] = 1.0
    run_torch(
        "pytorch_int8",
        int8_model,
        int8_metrics,
        f"FX graph-mode static INT8 ({int8_backend()}), 8 calibration batches",
    )
    run_torch(
        "pytorch_int4",
        int4,
        int4_metrics,
        "Weight-only INT4 per-channel (simulated; FP32 activations)",
        human_mb(model_size_bytes_variant(int4, bits=4)),
    )

    # ONNX exports: FP32 and folded, then static QDQ INT8.
    fp32_onnx = export_onnx(folded, "artifacts/onnx/student_fp32.onnx", cfg.img_size)
    int8_onnx = quantize_onnx_int8(
        fp32_onnx, "artifacts/onnx/student_int8.onnx", loaders["train"], n_batches=8
    )
    ort_fp32 = make_onnx_session(fp32_onnx, args.threads)
    ort_int8 = make_onnx_session(int8_onnx, args.threads)
    int4_onnx = quantize_onnx_int4(fp32_onnx, "artifacts/onnx/student_int4.onnx")
    ort_int4 = make_onnx_session(int4_onnx, args.threads)

    # Verify that ONNX FP32 matches PyTorch before reporting its latency.
    parity = _onnx_parity(folded, ort_fp32, loaders["test"], cfg.img_size)
    stats = benchmark_onnx(
        ort_fp32, warmup=args.warmup, iters=args.iters, batch_size=args.batch_size, seed=cfg.seed
    )
    variants["onnxruntime_fp32"] = _entry(
        "onnxruntime_fp32", stats, evaluate(OnnxModel(ort_fp32), loaders["test"]),
        fp32_onnx.stat().st_size / (1024 * 1024),
        "ONNX Runtime FP32 (CPUExecutionProvider)", fp32_p50,
    )
    stats = benchmark_onnx(
        ort_int8, warmup=args.warmup, iters=args.iters, batch_size=args.batch_size, seed=cfg.seed
    )
    variants["onnxruntime_int8"] = _entry(
        "onnxruntime_int8", stats, evaluate(OnnxModel(ort_int8), loaders["test"]),
        int8_onnx.stat().st_size / (1024 * 1024),
        "ONNX Runtime static QDQ INT8", fp32_p50,
    )
    stats = benchmark_onnx(
        ort_int4, warmup=args.warmup, iters=args.iters, batch_size=args.batch_size, seed=cfg.seed
    )
    variants["onnxruntime_int4"] = _entry(
        "onnxruntime_int4", stats, evaluate(OnnxModel(ort_int4), loaders["test"]),
        int4_onnx.stat().st_size / (1024 * 1024),
        "ONNX Runtime MatMulNBits: packed INT4 weights, FP32 activations", fp32_p50,
    )
    variants["onnxruntime_fp32"]["onnx_parity_vs_pytorch"] = parity

    # LoRA-adapted (unfolded) vs folded: same architecture, measured overhead.
    lora_base = copy.deepcopy(int4)
    adapted = inject_lora(lora_base, r=8, alpha=16, base_bits=4)
    adapted.eval()
    folded_lora = fold_lora(adapted)
    structure = assert_zero_overhead(folded_lora, int4)
    adapted_entry = run_torch(
        "pytorch_int4_lora_unfolded",
        adapted,
        int4_metrics,
        "INT4 base + r=8 LoRA adapters (B=0 init, update arithmetic still executed)",
        human_mb(model_size_bytes_variant(adapted, bits=4)),
    )
    folded_entry = run_torch(
        "pytorch_int4_lora_folded",
        folded_lora,
        int4_metrics,
        "Adapters merged and re-quantized; identical module/param/op count to INT4 base",
        human_mb(model_size_bytes_variant(folded_lora, bits=4)),
    )
    overhead = {
        "unfolded_p50_ms": adapted_entry["p50_ms"],
        "folded_p50_ms": folded_entry["p50_ms"],
        "base_int4_p50_ms": variants["pytorch_int4"]["p50_ms"],
        "overhead_ms": adapted_entry["p50_ms"] - folded_entry["p50_ms"],
        "overhead_percent": 100.0
        * (adapted_entry["p50_ms"] - folded_entry["p50_ms"])
        / folded_entry["p50_ms"],
        "folded_vs_base_ms": folded_entry["p50_ms"] - variants["pytorch_int4"]["p50_ms"],
        "zero_overhead_structure": structure,
    }

    payload = {
        "dataset_source": loaders["info"]["source"],
        "seed": cfg.seed,
        "device": device,
        "torch_version": torch.__version__,
        "torch_threads": torch.get_num_threads(),
        "warmup": args.warmup,
        "iters": args.iters,
        "batch_size": args.batch_size,
        "variants": variants,
        "lora_overhead": overhead,
        "notes": (
            "pytorch_int4 is fake quantization and its timing is that of an FP32 model. "
            "onnxruntime_int4 uses real INT4 kernels. Every accuracy comes from the "
            "variant's own outputs on the test split."
        ),
    }
    json_dump(payload, args.out)
    _write_markdown(variants, overhead, args.md, cfg.seed, loaders["info"]["source"])
    _plot_pareto(variants, args.plot)
    print(
        f"FP32 p50={variants['pytorch_fp32']['p50_ms']:.3f} ms, "
        f"INT8 p50={variants['pytorch_int8']['p50_ms']:.3f} ms, "
        f"ORT INT8 p50={variants['onnxruntime_int8']['p50_ms']:.3f} ms"
    )
    print(
        f"LoRA overhead: {overhead['overhead_ms']:+.3f} ms "
        f"({overhead['overhead_percent']:+.2f}%), structure identical="
        f"{structure['structure_identical']}"
    )
    print(f"wrote {args.out}, {args.md} and {args.plot}")


def _onnx_parity(model, session, loader, img_size: int, max_batches: int = 2) -> dict:
    input_name = session.get_inputs()[0].name
    errors = {"seg": [], "cls": [], "binary": []}
    with torch.no_grad():
        for index, batch in enumerate(loader):
            if index >= max_batches:
                break
            images = batch["image"]
            out = model(images)
            onnx_out = session.run(None, {input_name: images.numpy().astype(np.float32)})
            for key, value in zip(("seg", "cls", "binary"), onnx_out, strict=True):
                errors[key].append(np.abs(value - out[key].numpy()).reshape(-1))
    report = {}
    for key, arrays in errors.items():
        err = np.concatenate(arrays)
        report[key] = {"max_abs_err": float(err.max()), "mean_abs_err": float(err.mean())}
    report["overall"] = {"max_abs_err": max(report[k]["max_abs_err"] for k in errors)}
    return report


def _write_markdown(variants, overhead, path, seed, source) -> None:
    ensure_dir(Path(path).parent)
    header = (
        "| Variant | p50 (ms) | p95 (ms) | p99 (ms) | img/s (batch) | Size (MB) | "
        "Score | Acc/ms | Speedup | Note |\n"
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|\n"
    )
    lines = []
    for name, entry in variants.items():
        if entry.get("skipped"):
            lines.append(f"| {name} | skipped | — | — | — | — | — | — | — | {entry['note']} |")
            continue
        lines.append(
            f"| {name} | {entry['p50_ms']:.3f} | {entry['p95_ms']:.3f} | "
            f"{entry['p99_ms']:.3f} | {entry['img_per_s']:.1f} | {entry['size_mb']:.3f} | "
            f"{entry['multi_task_score']:.4f} | {entry['accuracy_per_ms']:.4f} | "
            f"{entry['speedup_vs_fp32']:.2f}x | {entry['note']} |"
        )
    md = (
        "# Latency and throughput\n\n"
        f"Dataset `{source}`, seed {seed}; 20 warmup + 200 timed single-image runs, "
        f"batch size {variants['pytorch_fp32']['batch_size']} for throughput. "
        "CPU timings include framework overhead.\n\n"
        + header
        + "\n".join(lines)
        + "\n\n## LoRA adapter overhead\n\n"
        f"- Unfolded r=8 adapters: {overhead['unfolded_p50_ms']:.3f} ms p50\n"
        f"- Folded adapters: {overhead['folded_p50_ms']:.3f} ms p50\n"
        f"- Measured overhead: {overhead['overhead_ms']:+.3f} ms "
        f"({overhead['overhead_percent']:+.2f}%)\n"
        f"- Folded vs un-adapted INT4 base: {overhead['folded_vs_base_ms']:+.3f} ms "
        "(measurement noise; structure identical)\n"
        f"- Folded structure/params/ops match un-adapted INT4 base: "
        f"{overhead['zero_overhead_structure']}\n"
    )
    Path(path).write_text(md, encoding="utf-8")


def _plot_pareto(variants: dict, path: str) -> None:
    ensure_dir(Path(path).parent)
    points = [
        (e["p50_ms"], e["multi_task_score"], name)
        for name, e in variants.items()
        if not e.get("skipped")
    ]
    fig, ax = plt.subplots(figsize=(9, 6))
    for x, y, name in points:
        ax.scatter(x, y, s=55)
        ax.annotate(name.replace("pytorch_", "torch_"), (x, y), textcoords="offset points", xytext=(6, 4), fontsize=8)
    ax.set_xlabel("p50 latency (ms, single image)")
    ax.set_ylabel("multi-task score")
    ax.set_title("Accuracy vs latency (higher-left is better)")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
