"""Mean and standard deviation of the ablation grid over several seeds."""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

METRICS = ("seg_miou", "cls_top1", "binary_f1", "multi_task_score")


def main() -> None:
    """Combine ``ablations.json`` files written by runs with different seeds."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="+", type=Path)
    parser.add_argument("--out", type=Path, default=Path("results/ablation_seeds.json"))
    args = parser.parse_args()
    runs = [json.loads(path.read_text()) for path in args.inputs]

    def spread(rows: list[dict]) -> dict:
        return {
            key: {
                "mean": statistics.mean(row[key] for row in rows),
                "std": statistics.stdev(row[key] for row in rows),
            }
            for key in METRICS
        }

    summary = {
        "dataset_source": runs[0]["dataset_source"],
        "seeds": [run["seed"] for run in runs],
        "teacher": spread([run["teacher_metrics"] for run in runs]),
        "rows": {
            row["name"]: spread([run["rows"][i] for run in runs])
            for i, row in enumerate(runs[0]["rows"])
        },
    }
    args.out.write_text(json.dumps(summary, indent=2) + "\n")
    for name, row in summary["rows"].items():
        score = row["multi_task_score"]
        print(f"{name:28} {score['mean']:.4f} +/- {score['std']:.4f}")


if __name__ == "__main__":
    main()
