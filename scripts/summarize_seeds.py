"""Combine runs with different seeds: the average scores and what each change does within the same seed."""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

METRICS = ("seg_miou", "cls_top1", "binary_f1", "multi_task_score")

# (what changes, changed row, row to compare it with)
COMPARISONS = (
    ("logit distillation", "student_fp32_logit_kd", "student_fp32_task"),
    ("feature distillation", "student_fp32_feature", "student_fp32_task"),
    ("both distillations", "student_fp32_dual", "student_fp32_task"),
    ("both distillations, INT8", "qat_int8_perchannel_dual", "qat_int8_perchannel_task"),
    ("both distillations, INT4", "qat_int4w_int8a_dual", "qat_int4w_int8a_task"),
    ("INT8 after training", "ptq_int8", "ptq_fp32"),
    ("INT4 after training", "ptq_w4_per_channel", "ptq_fp32"),
    ("INT8 during training", "qat_int8_perchannel_task", "student_fp32_task"),
    ("INT4 during training", "qat_int4w_int8a_task", "student_fp32_task"),
    ("QLoRA rank 4, folded, on INT4", "qlora_r4", "qlora_base"),
    ("QLoRA rank 8, folded, on INT4", "qlora_r8", "qlora_base"),
)


def load_run(folder: Path) -> tuple[dict, dict[str, dict]]:
    """Return the run's ablation file and the test metrics of every student variant."""
    ablations = json.loads((folder / "ablations.json").read_text())
    ptq = json.loads((folder / "ptq_results.json").read_text())["student"]["variants"]
    qlora = json.loads((folder / "qlora_results.json").read_text())["runs"]
    rows = {row["name"]: row for row in ablations["rows"]}
    for name in ("fp32", "ptq_int8", "w4_per_channel"):
        rows[f"ptq_{name.removeprefix('ptq_')}"] = ptq[name]["metrics"]
    rows["qlora_base"] = qlora[0]["base"]["metrics"]
    for run in qlora:
        rows[f"qlora_r{run['rank']}"] = run["folded"]["metrics"]
    return ablations, rows


def summarize(runs: list[tuple[dict, dict[str, dict]]]) -> dict:
    """Mean and standard deviation per variant, and score differences in points per seed."""

    def spread(rows: list[dict]) -> dict:
        return {
            key: {
                "mean": statistics.mean(row[key] for row in rows),
                "std": statistics.stdev(row[key] for row in rows),
            }
            for key in METRICS
        }

    changes = {}
    for label, changed, reference in COMPARISONS:
        points = [
            100 * (rows[changed]["multi_task_score"] - rows[reference]["multi_task_score"])
            for _, rows in runs
        ]
        changes[label] = {
            "mean_points": round(statistics.mean(points), 2),
            "points_per_seed": [round(p, 2) for p in points],
        }
    return {
        "dataset_source": runs[0][0]["dataset_source"],
        "seeds": [ablations["seed"] for ablations, _ in runs],
        "teacher": spread([ablations["teacher_metrics"] for ablations, _ in runs]),
        "rows": {name: spread([rows[name] for _, rows in runs]) for name in runs[0][1]},
        "changes": changes,
    }


def main() -> None:
    """Read one results folder per seed and write the combined file."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", nargs="+", type=Path, help="one results folder per seed")
    parser.add_argument("--out", type=Path, default=Path("results/ablation_seeds.json"))
    args = parser.parse_args()
    summary = summarize([load_run(folder) for folder in args.folders])
    args.out.write_text(json.dumps(summary, indent=2) + "\n")
    for name, row in {"teacher": summary["teacher"], **summary["rows"]}.items():
        score = row["multi_task_score"]
        print(f"{name:28} {score['mean']:.4f} +/- {score['std']:.4f}")
    for label, change in summary["changes"].items():
        print(f"{label:32} {change['mean_points']:+.2f}  {change['points_per_seed']}")


if __name__ == "__main__":
    main()
