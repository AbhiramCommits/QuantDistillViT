"""Run the 9-configuration ablation grid on the student and emit tables/plots."""

from __future__ import annotations

import argparse
import csv
import logging
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from quantdistillvit.config import load_config  # noqa: E402
from quantdistillvit.data import get_dataloaders  # noqa: E402
from quantdistillvit.distill import make_criterion  # noqa: E402
from quantdistillvit.metrics import evaluate, per_task_regression  # noqa: E402
from quantdistillvit.model import MultiTaskViT, student_cfg  # noqa: E402
from quantdistillvit.qat import convert_quantized, prepare_qat  # noqa: E402
from quantdistillvit.quant import compression_ratio, model_size_bytes_variant  # noqa: E402
from quantdistillvit.train import load_checkpoint, train  # noqa: E402
from quantdistillvit.utils import (  # noqa: E402
    checkpoint_dir,
    ensure_dir,
    human_mb,
    json_dump,
    set_seed,
)

LOGGER = logging.getLogger(__name__)

ROW_SPECS = [
    {
        "id": 1,
        "name": "student_fp32_task",
        "family": "fp32",
        "precision": "FP32",
        "distillation": "task only",
        "w_bits": 32,
        "a_bits": 32,
        "scheme": "fp32",
    },
    {
        "id": 2,
        "name": "student_fp32_logit_kd",
        "family": "fp32",
        "precision": "FP32",
        "distillation": "logit KD",
        "w_bits": 32,
        "a_bits": 32,
        "scheme": "fp32",
    },
    {
        "id": 3,
        "name": "student_fp32_feature",
        "family": "fp32",
        "precision": "FP32",
        "distillation": "feature matching",
        "w_bits": 32,
        "a_bits": 32,
        "scheme": "fp32",
    },
    {
        "id": 4,
        "name": "student_fp32_dual",
        "family": "fp32",
        "precision": "FP32",
        "distillation": "dual",
        "w_bits": 32,
        "a_bits": 32,
        "scheme": "fp32",
    },
    {
        "id": 5,
        "name": "qat_int8_pertensor_task",
        "family": "qat",
        "precision": "QAT INT8",
        "distillation": "task only",
        "w_bits": 8,
        "a_bits": 8,
        "scheme": "per_tensor_symmetric",
    },
    {
        "id": 6,
        "name": "qat_int8_perchannel_task",
        "family": "qat",
        "precision": "QAT INT8",
        "distillation": "task only",
        "w_bits": 8,
        "a_bits": 8,
        "scheme": "per_channel_symmetric",
    },
    {
        "id": 7,
        "name": "qat_int8_perchannel_dual",
        "family": "qat",
        "precision": "QAT INT8",
        "distillation": "dual",
        "w_bits": 8,
        "a_bits": 8,
        "scheme": "per_channel_symmetric",
    },
    {
        "id": 8,
        "name": "qat_int4w_int8a_task",
        "family": "qat",
        "precision": "QAT INT4W/INT8A",
        "distillation": "task only",
        "w_bits": 4,
        "a_bits": 8,
        "scheme": "per_channel_symmetric",
    },
    {
        "id": 9,
        "name": "qat_int4w_int8a_dual",
        "family": "qat",
        "precision": "QAT INT4W/INT8A",
        "distillation": "dual",
        "w_bits": 4,
        "a_bits": 8,
        "scheme": "per_channel_symmetric",
    },
]


def _criterion_for(spec, cfg, base_cfg):
    """Build a dual distillation criterion for a row (feature/logit switches)."""
    use_feature = "feature" in spec["distillation"] or spec["distillation"] == "dual"
    use_logit = "logit" in spec["distillation"] or spec["distillation"] == "dual"
    return make_criterion(
        cfg,
        student_dim=base_cfg.dim,
        teacher_dim=cfg.dim,
        n_student_blocks=base_cfg.depth,
        n_teacher_blocks=cfg.depth,
        use_feature=use_feature,
        use_logit=use_logit,
    )


def _row_from_metrics(spec, metrics, teacher_metrics, size_bytes, fp32_bytes, params, train_time, extra):
    row = {
        **spec,
        "seg_miou": metrics["seg_miou"],
        "pixel_acc": metrics["pixel_acc"],
        "cls_top1": metrics["cls_top1"],
        "binary_f1": metrics["binary_f1"],
        "multi_task_score": metrics["multi_task_score"],
        "size_bytes": size_bytes,
        "size_mb": human_mb(size_bytes),
        "compression_ratio": compression_ratio(fp32_bytes, size_bytes),
        "params": params,
        "train_time_s": round(train_time, 3),
        "teacher_multi_task_score": teacher_metrics["multi_task_score"],
    }
    row.update(per_task_regression(teacher_metrics, metrics))
    row.update(extra)
    return row


def main() -> None:
    """Train/evaluate all rows and write CSV, JSON, markdown and a PNG figure."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--qat-epochs", type=int, default=None)
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--max-train", type=int, default=None)
    parser.add_argument("--max-val", type=int, default=None)
    parser.add_argument("--max-test", type=int, default=None)
    parser.add_argument("--csv", default="results/ablations.csv")
    parser.add_argument("--json", default="results/ablations.json")
    parser.add_argument("--md", default="results/ablation_table.md")
    parser.add_argument("--plot", default="artifacts/plots/ablation.png")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    base = load_config(args.config)
    student_model, student_ckpt_cfg, _ = load_checkpoint(checkpoint_dir() / "student.pt")
    teacher, teacher_ckpt_cfg, _ = load_checkpoint(checkpoint_dir() / "teacher.pt")
    cfg = student_cfg(
        base,
        epochs=args.epochs,
        synthetic=args.synthetic or base.synthetic or student_ckpt_cfg.synthetic,
        max_train=args.max_train if args.max_train is not None else base.max_train,
        max_val=args.max_val if args.max_val is not None else base.max_val,
        max_test=args.max_test if args.max_test is not None else base.max_test,
        seed=base.seed,
    )
    qat_epochs = args.qat_epochs if args.qat_epochs is not None else cfg.epochs
    set_seed(cfg.seed)
    loaders = get_dataloaders(cfg)
    device = cfg.device

    teacher_metrics = evaluate(teacher, loaders["test"], device)
    fp32_bytes = model_size_bytes_variant(student_model)
    rows: list[dict] = []
    LOGGER.info("teacher score=%.4f", teacher_metrics["multi_task_score"])

    for spec in ROW_SPECS:
        run_name = f"ablation_{spec['id']:02d}_{spec['name']}"
        LOGGER.info("=== row %d: %s ===", spec["id"], spec["name"])
        set_seed(cfg.seed)
        if spec["id"] == 1:
            metrics = evaluate(student_model, loaders["test"], device)
            params = sum(p.numel() for p in student_model.parameters())
            row = _row_from_metrics(
                spec, metrics, teacher_metrics, fp32_bytes, fp32_bytes, params, 0.0,
                {
                    "epochs_run": 0,
                    "initialization": "step-2 student checkpoint",
                    "simulated": False,
                    "notes": "Baseline from Step 2 (same checkpoint distillation starts from).",
                },
            )
            rows.append(row)
            continue

        if spec["family"] == "fp32":
            model = MultiTaskViT(student_cfg(cfg))
            criterion = _criterion_for(spec, teacher_ckpt_cfg, cfg)
            hooks = {"teacher": teacher, "distill": criterion}
            result = train(
                model,
                loaders,
                cfg.with_overrides(epochs=cfg.epochs),
                hooks=hooks,
                run_name=run_name,
            )
            size_bytes = model_size_bytes_variant(model)
            simulated = False
            init = "random"
            epochs_run = cfg.epochs
        else:
            model = MultiTaskViT(student_cfg(cfg))
            criterion = _criterion_for(spec, teacher_ckpt_cfg, cfg)
            hooks = None
            if spec["distillation"] == "dual":
                hooks = {"teacher": teacher, "distill": criterion}
            prepared = prepare_qat(
                model,
                w_bits=spec["w_bits"],
                a_bits=spec["a_bits"],
                per_channel=spec["scheme"] == "per_channel_symmetric",
            )
            result = train(
                prepared,
                loaders,
                cfg.with_overrides(epochs=qat_epochs),
                hooks=hooks,
                run_name=run_name,
            )
            model = convert_quantized(prepared)
            size_bytes = model_size_bytes_variant(
                model, bits=spec["w_bits"] if spec["w_bits"] == 4 else None
            )
            simulated = spec["w_bits"] == 4
            init = "random (QAT from scratch)"
            epochs_run = qat_epochs

        # Converted INT8 modules only have CPU kernels.
        metrics = evaluate(model, loaders["test"], "cpu" if spec["w_bits"] == 8 else device)
        params = sum(p.numel() for p in model.parameters())
        extra = {
            "epochs_run": epochs_run,
            "initialization": init,
            "simulated": simulated,
            "notes": (
                "INT4 weights are fake-quantised; no native INT4 CPU kernel."
                if simulated
                else "FX graph-mode quantization."
                if spec["family"] == "qat"
                else "Full-precision student."
            ),
        }
        row = _row_from_metrics(
            spec, metrics, teacher_metrics, size_bytes, fp32_bytes, params,
            result["train_time_s"], extra,
        )
        rows.append(row)
        LOGGER.info(
            "row %d score=%.4f delta_vs_teacher=%+.4f size=%s MB",
            spec["id"],
            metrics["multi_task_score"],
            row["delta_multi_task_score"],
            row["size_mb"],
        )

    ensure_dir(Path(args.csv).parent)
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with open(args.csv, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    payload = {
        "dataset_source": loaders["info"]["source"],
        "seed": cfg.seed,
        "teacher_metrics": teacher_metrics,
        "fp32_student_size_mb": human_mb(fp32_bytes),
        "epochs_fp32": cfg.epochs,
        "epochs_qat": qat_epochs,
        "feature_mapping": "student block i -> teacher block round(i * Nt / Ns)",
        "rows": rows,
    }
    json_dump(payload, args.json)

    header = (
        "| # | Config | Precision | Distill | Score | mIoU | Top-1 | F1 | "
        "ΔmIoU | ΔTop-1 | ΔF1 | Size (MB) |\n"
        "|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|\n"
    )
    lines = [
        f"| {r['id']} | {r['name']} | {r['precision']} | {r['distillation']} | "
        f"{r['multi_task_score']:.4f} | {r['seg_miou']:.4f} | {r['cls_top1']:.4f} | "
        f"{r['binary_f1']:.4f} | {r['delta_seg_miou']:+.4f} | {r['delta_cls_top1']:+.4f} | "
        f"{r['delta_binary_f1']:+.4f} | {r['size_mb']:.4f} |"
        for r in rows
    ]
    md = (
        "# Ablation grid (student)\n\n"
        f"Dataset: `{loaders['info']['source']}`, seed {cfg.seed}. "
        f"Signed deltas are relative to the FP32 teacher "
        f"(score {teacher_metrics['multi_task_score']:.4f}).\n\n"
        + header
        + "\n".join(lines)
        + "\n"
    )
    Path(args.md).write_text(md, encoding="utf-8")

    _plot(rows, teacher_metrics["multi_task_score"], args.plot)
    print(md)
    print(f"wrote {args.csv}, {args.json}, {args.md} and {args.plot}")


def _plot(rows: list[dict], teacher_score: float, path: str) -> None:
    ensure_dir(Path(path).parent)
    labels = [f"{r['id']}" for r in rows]
    scores = [r["multi_task_score"] for r in rows]
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))
    axes[0].bar(labels, scores, color="#4C72B0")
    axes[0].axhline(teacher_score, color="#C44E52", linestyle="--", label="FP32 teacher")
    axes[0].set_ylim(0, 1.0)
    axes[0].set_xlabel("configuration #")
    axes[0].set_ylabel("multi-task score")
    axes[0].set_title("Accuracy by configuration")
    axes[0].legend()
    width = 0.26
    positions = list(range(len(rows)))
    for offset, (key, label, color) in enumerate(
        [
            ("delta_seg_miou", "Δ mIoU", "#55A868"),
            ("delta_cls_top1", "Δ top-1", "#4C72B0"),
            ("delta_binary_f1", "Δ F1", "#8172B2"),
        ]
    ):
        values = [r[key] for r in rows]
        axes[1].bar([p + (offset - 1) * width for p in positions], values, width, label=label, color=color)
    axes[1].axhline(0.0, color="black", linewidth=0.8)
    axes[1].set_xticks(positions)
    axes[1].set_xticklabels(labels)
    axes[1].set_xlabel("configuration #")
    axes[1].set_ylabel("signed delta vs teacher")
    axes[1].set_title("Per-task regression")
    axes[1].legend()
    fig.suptitle("QuantDistillViT ablation grid")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
