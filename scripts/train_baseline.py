"""Train one FP32 baseline role (teacher or student) and update results/baselines.json."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from quantdistillvit.config import load_config  # noqa: E402
from quantdistillvit.data import get_dataloaders  # noqa: E402
from quantdistillvit.metrics import evaluate  # noqa: E402
from quantdistillvit.model import MultiTaskViT, student_cfg, teacher_cfg  # noqa: E402
from quantdistillvit.train import checkpoint_summary, train  # noqa: E402
from quantdistillvit.utils import (  # noqa: E402
    checkpoint_dir,
    ensure_dir,
    human_mb,
    json_dump,
    json_load,
    model_size_bytes,
    set_seed,
)


def build_role_config(role: str, base, args) -> object:
    """Return the architecture config for ``role`` with CLI overrides applied."""
    factory = teacher_cfg if role == "teacher" else student_cfg
    cfg = factory(
        base,
        epochs=args.epochs,
        lr=args.lr,
        batch_size=args.batch_size,
        seed=args.seed,
        synthetic=args.synthetic or base.synthetic,
        max_train=args.max_train if args.max_train is not None else base.max_train,
        max_val=args.max_val if args.max_val is not None else base.max_val,
        max_test=args.max_test if args.max_test is not None else base.max_test,
    )
    return cfg.with_overrides(run_name=role)


def main() -> None:
    """Train a baseline, evaluate the test split and merge the results JSON."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--role", choices=["teacher", "student"], required=True)
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--max-train", type=int, default=None)
    parser.add_argument("--max-val", type=int, default=None)
    parser.add_argument("--max-test", type=int, default=None)
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--out", default=None)
    parser.add_argument("--results", default="results/baselines.json")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    base = load_config(args.config)
    cfg = build_role_config(args.role, base, args)
    set_seed(cfg.seed)
    loaders = get_dataloaders(cfg)
    model = MultiTaskViT(cfg)
    out = args.out or str(checkpoint_dir() / f"{args.role}.pt")

    print(
        f"training {args.role}: params={sum(p.numel() for p in model.parameters()):,} "
        f"source={loaders['info']['source']} epochs={cfg.epochs}"
    )
    result = train(model, loaders, cfg, checkpoint_path=out, run_name=args.role)
    test_metrics = evaluate(model, loaders["test"], cfg.device)
    summary = checkpoint_summary(model, test_metrics)
    summary.update(
        {
            "role": args.role,
            "config": {
                "dim": cfg.dim,
                "depth": cfg.depth,
                "heads": cfg.heads,
                "img_size": cfg.img_size,
                "patch": cfg.patch,
                "epochs": cfg.epochs,
                "batch_size": cfg.batch_size,
                "lr": cfg.lr,
                "seed": cfg.seed,
            },
            "train_time_s": result["train_time_s"],
            "best_epoch": result["best_epoch"],
            "best_val_score": result["best_val_score"],
            "checkpoint": str(out),
            "dataset_source": loaders["info"]["source"],
            "n_train": loaders["info"]["splits"]["train"],
            "n_test": loaders["info"]["splits"]["test"],
            "fp32_size_bytes": model_size_bytes(model),
        }
    )

    results_path = Path(args.results)
    payload = json_load(results_path) if results_path.exists() else {}
    payload[args.role] = summary
    if "teacher" in payload and "student" in payload:
        teacher = payload["teacher"]
        student = payload["student"]
        payload["comparison"] = {
            "delta_multi_task_score_student_minus_teacher": float(
                student["multi_task_score"] - teacher["multi_task_score"]
            ),
            "size_ratio_teacher_over_student": round(
                teacher["size_mb"] / student["size_mb"], 4
            ),
        }
    json_dump(payload, results_path)
    ensure_dir("artifacts")
    json_dump(
        {
            "role": args.role,
            "dataset_source": loaders["info"]["source"],
            "splits": loaders["info"]["splits"],
            "metrics": test_metrics,
            "params": summary["params"],
            "size_mb": summary["size_mb"],
        },
        f"artifacts/baseline_{args.role}.json",
    )
    print(
        f"{args.role}: {test_metrics} | {human_mb(model_size_bytes(model))} MB | "
        f"train {result['train_time_s']:.1f}s"
    )
    print(f"wrote {results_path}")


if __name__ == "__main__":
    main()
