"""Run the complete QuantDistillViT study end to end.

Full mode refreshes every file in ``results/``.  ``--smoke`` runs one epoch on
tiny splits and writes into ``artifacts/smoke/`` so CI never overwrites the
committed full-run artifacts.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PYTHON = sys.executable


def run(command: list[str], env: dict[str, str]) -> None:
    """Run one pipeline command, streaming output and failing loudly."""
    print("\n$ " + " ".join(command), flush=True)
    start = time.perf_counter()
    subprocess.run(command, cwd=ROOT, env=env, check=True)  # noqa: S603
    print(f"[{time.perf_counter() - start:.1f}s] ok", flush=True)


def main() -> None:
    """Execute dataset -> baselines -> PTQ -> ablations -> QLoRA -> bench -> JAX."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--smoke", action="store_true", help="1 epoch, tiny splits, CI mode")
    parser.add_argument("--synthetic", action="store_true", help="force the synthetic dataset")
    parser.add_argument("--teacher-epochs", type=int, default=None)
    parser.add_argument("--student-epochs", type=int, default=None)
    parser.add_argument("--ablation-epochs", type=int, default=None)
    parser.add_argument("--qlora-epochs", type=int, default=None)
    parser.add_argument("--results-dir", default=None)
    parser.add_argument("--skip-jax", action="store_true")
    args = parser.parse_args()

    smoke = args.smoke
    results = Path(args.results_dir) if args.results_dir else (
        Path("artifacts/smoke/results") if smoke else Path("results")
    )
    plots = Path("artifacts/smoke/plots") if smoke else Path("artifacts/plots")
    ckpt = Path("artifacts/smoke/ckpt") if smoke else Path("artifacts/ckpt")
    for directory in (results, plots, ckpt):
        directory.mkdir(parents=True, exist_ok=True)

    teacher_epochs = args.teacher_epochs or (1 if smoke else 30)
    student_epochs = args.student_epochs or (1 if smoke else 30)
    ablation_epochs = args.ablation_epochs or (1 if smoke else 30)
    qlora_epochs = args.qlora_epochs or (1 if smoke else 10)
    bench_warmup, bench_iters = (5, 20) if smoke else (20, 200)

    env = os.environ.copy()
    env["QDV_CKPT_DIR"] = str(ckpt)
    if smoke or args.synthetic:
        env["QDV_SYNTHETIC"] = "1"
    synthetic_flag = ["--synthetic"] if (smoke or args.synthetic) else []
    split_flags = (
        ["--max-train", "64", "--max-val", "32", "--max-test", "32"] if smoke else []
    )

    python = PYTHON
    run(
        [python, "scripts/make_dataset_report.py", "--config", args.config, "--out", str(results / "dataset_report.json"), *synthetic_flag],
        env,
    )
    run(
        [
            python, "scripts/train_baseline.py", "--config", args.config, "--role", "teacher",
            "--epochs", str(teacher_epochs), "--out", str(ckpt / "teacher.pt"),
            "--results", str(results / "baselines.json"), *synthetic_flag, *split_flags,
        ],
        env,
    )
    run(
        [
            python, "scripts/train_baseline.py", "--config", args.config, "--role", "student",
            "--epochs", str(student_epochs), "--out", str(ckpt / "student.pt"),
            "--results", str(results / "baselines.json"), *synthetic_flag, *split_flags,
        ],
        env,
    )
    run(
        [
            python, "scripts/run_ptq.py", "--config", args.config, "--out", str(results / "ptq_results.json"),
            "--folding-out", str(results / "folding_parity.json"), *synthetic_flag,
            *(["--max-test", "32"] if smoke else []),
        ],
        env,
    )
    run(
        [
            python, "scripts/run_ablations.py", "--config", args.config, "--epochs", str(ablation_epochs),
            "--csv", str(results / "ablations.csv"), "--json", str(results / "ablations.json"),
            "--md", str(results / "ablation_table.md"), "--plot", str(plots / "ablation.png"),
            *synthetic_flag, *split_flags,
        ],
        env,
    )
    run(
        [
            python, "scripts/summarize.py", "--csv", str(results / "ablations.csv"),
            "--out", str(results / "headline_summary.json"),
        ],
        env,
    )
    run(
        [
            python, "scripts/run_qlora.py", "--config", args.config, "--epochs", str(qlora_epochs),
            "--out", str(results / "qlora_results.json"), *synthetic_flag, *split_flags,
        ],
        env,
    )
    run(
        [
            python, "scripts/run_bench.py", "--config", args.config, "--warmup", str(bench_warmup),
            "--iters", str(bench_iters), "--out", str(results / "latency.json"),
            "--md", str(results / "latency_table.md"), "--plot", str(plots / "pareto.png"),
            *synthetic_flag,
        ],
        env,
    )
    if not args.skip_jax:
        run(
            [
                python, "scripts/jax_parity.py", "--config", args.config, "--batches", "1" if smoke else "2",
                "--batch-size", "4" if smoke else "8",
                "--out", str(results / "jax_parity.json"), *synthetic_flag,
            ],
            env,
        )

    print("\nPipeline complete. Artifacts:")
    for path in sorted(results.glob("*")):
        print(f"  {path}  ({path.stat().st_size} bytes)")
    for path in sorted(plots.glob("*.png")):
        print(f"  {path}  ({path.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
