"""QLoRA: fine-tune LoRA adapters on a frozen INT4 student, then fold them back."""

from __future__ import annotations

import argparse
import copy
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from quantdistillvit.config import load_config  # noqa: E402
from quantdistillvit.data import get_dataloaders  # noqa: E402
from quantdistillvit.distill import make_criterion  # noqa: E402
from quantdistillvit.lora import (  # noqa: E402
    assert_zero_overhead,
    fold_lora,
    freeze_base_enable_adapters,
    inject_lora,
    trainable_parameter_summary,
)
from quantdistillvit.metrics import evaluate  # noqa: E402
from quantdistillvit.model import student_cfg  # noqa: E402
from quantdistillvit.quant import (  # noqa: E402
    apply_weight_only_quant,
    fold_norms,
    model_size_bytes_variant,
    parity_report,
)
from quantdistillvit.train import load_checkpoint, train  # noqa: E402
from quantdistillvit.utils import checkpoint_dir, human_mb, json_dump, set_seed  # noqa: E402

LOGGER = logging.getLogger(__name__)
METRIC_TOLERANCE = 0.02
LOGIT_TOLERANCE = 5.0


def build_int4_base(student_model):
    """Fold norms then fake-quantise all weights to INT4 per-channel."""
    return apply_weight_only_quant(fold_norms(student_model), bits=4, scheme="per_channel_symmetric")


def run_rank(base_model, teacher, cfg, loaders, rank: int, epochs: int, teacher_metrics) -> dict:
    """Fine-tune adapters for one rank, fold and evaluate before/after."""
    set_seed(cfg.seed)
    base = copy.deepcopy(base_model)
    base_metrics = evaluate(base, loaders["test"], cfg.device)

    adapted = copy.deepcopy(base)
    inject_lora(adapted, r=rank, alpha=2 * rank, base_bits=4, base_scheme="per_channel_symmetric")
    freeze_base_enable_adapters(adapted)
    adapter_summary = trainable_parameter_summary(adapted)
    criterion = make_criterion(
        cfg,
        student_dim=cfg.dim,
        teacher_dim=teacher.cfg.dim,
        n_student_blocks=cfg.depth,
        n_teacher_blocks=teacher.cfg.depth,
        use_feature=True,
        use_logit=True,
    )
    LOGGER.info(
        "QLoRA r=%d: %s (%.2f%% trainable)",
        rank,
        adapter_summary,
        adapter_summary["trainable_percent"],
    )
    result = train(
        adapted,
        loaders,
        cfg.with_overrides(epochs=epochs),
        hooks={"teacher": teacher, "distill": criterion},
        run_name=f"qlora_r{rank}",
    )
    adapted_metrics = evaluate(adapted, loaders["test"], cfg.device)

    folded = fold_lora(adapted)
    overhead = assert_zero_overhead(folded, base)
    folded_metrics = evaluate(folded, loaders["test"], cfg.device)
    parity = parity_report(adapted, folded, loaders["test"], max_batches=2, device=cfg.device)
    gap = teacher_metrics["multi_task_score"] - base_metrics["multi_task_score"]
    recovery = (
        (folded_metrics["multi_task_score"] - base_metrics["multi_task_score"]) / gap
        if gap > 0
        else 0.0
    )
    metric_delta = {
        key: float(folded_metrics[key] - adapted_metrics[key])
        for key in ("seg_miou", "cls_top1", "binary_f1", "multi_task_score")
    }
    fold_pass = all(abs(value) <= METRIC_TOLERANCE for value in metric_delta.values())
    fold_pass = bool(fold_pass and parity["overall"]["max_abs_err"] < LOGIT_TOLERANCE)
    return {
        "rank": rank,
        "alpha": 2 * rank,
        "base": {
            "metrics": base_metrics,
            "size_mb": human_mb(model_size_bytes_variant(base, bits=4)),
            "simulated_int4": True,
        },
        "adapters": adapter_summary,
        "fine_tune": {
            "epochs": epochs,
            "train_time_s": result["train_time_s"],
            "best_epoch": result["best_epoch"],
            "best_val_score": result["best_val_score"],
        },
        "adapted_unfolded": {
            "metrics": adapted_metrics,
            "size_mb": human_mb(model_size_bytes_variant(adapted, bits=4)),
        },
        "folded": {
            "metrics": folded_metrics,
            "size_mb": human_mb(model_size_bytes_variant(folded, bits=4)),
            "folding": "merged B@A*scale, re-quantized INT4 per-channel",
        },
        "fold_parity": parity,
        "fold_tolerance": {
            "metric_abs_delta": METRIC_TOLERANCE,
            "logit_max_abs_err": LOGIT_TOLERANCE,
        },
        "fold_pass": fold_pass,
        "metric_delta_after_folding": metric_delta,
        "zero_overhead": overhead,
        "recovery_vs_teacher": round(float(recovery), 6),
        "teacher_score": teacher_metrics["multi_task_score"],
    }


def main() -> None:
    """Run QLoRA for r=4 and r=8, folding and verifying zero overhead."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--ranks", default="4,8")
    parser.add_argument("--max-train", type=int, default=None)
    parser.add_argument("--max-val", type=int, default=None)
    parser.add_argument("--max-test", type=int, default=None)
    parser.add_argument("--out", default="results/qlora_results.json")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    base_cfg = load_config(args.config)
    student_model, student_ckpt_cfg, _ = load_checkpoint(checkpoint_dir() / "student.pt")
    teacher, teacher_ckpt_cfg, _ = load_checkpoint(checkpoint_dir() / "teacher.pt")
    cfg = student_cfg(
        base_cfg,
        synthetic=args.synthetic or base_cfg.synthetic or student_ckpt_cfg.synthetic,
        max_train=args.max_train if args.max_train is not None else base_cfg.max_train,
        max_val=args.max_val if args.max_val is not None else base_cfg.max_val,
        max_test=args.max_test if args.max_test is not None else base_cfg.max_test,
        seed=base_cfg.seed,
    )
    set_seed(cfg.seed)
    loaders = get_dataloaders(cfg)
    teacher_metrics = evaluate(teacher, loaders["test"], cfg.device)
    int4_base = build_int4_base(student_model)

    payload = {
        "dataset_source": loaders["info"]["source"],
        "seed": cfg.seed,
        "device": cfg.device,
        "base_precision": "INT4 weights per-channel (simulated), FP32 activations",
        "distillation": "dual (feature matching + logit KD)",
        "fold_tolerance": {
            "metric_abs_delta": METRIC_TOLERANCE,
            "logit_max_abs_err": LOGIT_TOLERANCE,
        },
        "teacher_metrics": teacher_metrics,
        "runs": [],
    }
    for rank in [int(value) for value in args.ranks.split(",") if value]:
        run = run_rank(int4_base, teacher, cfg, loaders, rank, args.epochs, teacher_metrics)
        payload["runs"].append(run)
        LOGGER.info(
            "r=%d base=%.4f adapted=%.4f folded=%.4f fold_err=%.4g recovery=%.1f%%",
            rank,
            run["base"]["metrics"]["multi_task_score"],
            run["adapted_unfolded"]["metrics"]["multi_task_score"],
            run["folded"]["metrics"]["multi_task_score"],
            run["fold_parity"]["overall"]["max_abs_err"],
            100 * run["recovery_vs_teacher"],
        )
    payload["all_fold_pass"] = all(run["fold_pass"] for run in payload["runs"])
    json_dump(payload, args.out)
    print(
        f"QLoRA: all fold parity pass={payload['all_fold_pass']} "
        f"(metric tolerance {METRIC_TOLERANCE}, logit tolerance {LOGIT_TOLERANCE})"
    )
    for run in payload["runs"]:
        print(
            f"r={run['rank']}: trainable {run['adapters']['trainable_percent']:.2f}% | "
            f"base {run['base']['metrics']['multi_task_score']:.4f} -> "
            f"adapted {run['adapted_unfolded']['metrics']['multi_task_score']:.4f} -> "
            f"folded {run['folded']['metrics']['multi_task_score']:.4f} | "
            f"recovery {100 * run['recovery_vs_teacher']:.1f}%"
        )
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
