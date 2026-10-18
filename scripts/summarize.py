"""Recompute headline deltas from results/ablations.csv (no hand-typed numbers)."""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from quantdistillvit.utils import json_dump  # noqa: E402


def load_rows(path: str | Path) -> dict[int, dict[str, str]]:
    """Load the ablation CSV keyed by configuration id."""
    with open(path, newline="", encoding="utf-8") as handle:
        return {int(row["id"]): row for row in csv.DictReader(handle)}


def _f(row: dict[str, str], key: str) -> float:
    return float(row[key])


def summarize(rows: dict[int, dict[str, str]]) -> dict:
    """Compute recovery fractions and separate distillation contributions."""
    teacher = _f(rows[1], "teacher_multi_task_score")
    baseline = _f(rows[1], "multi_task_score")
    logit = _f(rows[2], "multi_task_score")
    feature = _f(rows[3], "multi_task_score")
    dual = _f(rows[4], "multi_task_score")
    int8_pt = _f(rows[5], "multi_task_score")
    int8_pc = _f(rows[6], "multi_task_score")
    int8_dual = _f(rows[7], "multi_task_score")
    int4 = _f(rows[8], "multi_task_score")
    int4_dual = _f(rows[9], "multi_task_score")

    int4_drop = teacher - int4
    int4_recovery = (int4_dual - int4) / int4_drop if int4_drop > 0 else 0.0
    int8_drop = teacher - int8_pc
    int8_recovery = (int8_dual - int8_pc) / int8_drop if int8_drop > 0 else 0.0

    summary = {
        "teacher_score": teacher,
        "student_baseline_score": baseline,
        "student_gap_to_teacher": teacher - baseline,
        "int4_task_score": int4,
        "int4_dual_score": int4_dual,
        "int4_drop_points": round(int4_drop * 100, 4),
        "int4_dual_gain_points": round((int4_dual - int4) * 100, 4),
        "int4_recovery_fraction": round(int4_recovery, 6),
        "int4_recovery_percent": round(100 * int4_recovery, 3),
        "int8_perchannel_task_score": int8_pc,
        "int8_perchannel_dual_score": int8_dual,
        "int8_drop_points": round(int8_drop * 100, 4),
        "int8_dual_gain_points": round((int8_dual - int8_pc) * 100, 4),
        "int8_recovery_fraction": round(int8_recovery, 6),
        "int8_recovery_percent": round(100 * int8_recovery, 3),
        "logit_kd_gain_vs_baseline_points": round((logit - baseline) * 100, 4),
        "feature_kd_gain_vs_baseline_points": round((feature - baseline) * 100, 4),
        "dual_gain_vs_baseline_points": round((dual - baseline) * 100, 4),
        "dual_minus_logit_points": round((dual - logit) * 100, 4),
        "dual_minus_feature_points": round((dual - feature) * 100, 4),
        "int8_pertensor_score": int8_pt,
    }
    summary["headline"] = (
        f"Dual distillation recovers {summary['int4_recovery_percent']:.1f}% of the "
        f"{summary['int4_drop_points']:.2f}-point INT4 drop "
        f"({int4:.4f} -> {int4_dual:.4f}; teacher {teacher:.4f})."
    )
    summary["int8_headline"] = (
        f"Dual distillation recovers {summary['int8_recovery_percent']:.1f}% of the "
        f"{summary['int8_drop_points']:.2f}-point INT8 per-channel drop "
        f"({int8_pc:.4f} -> {int8_dual:.4f})."
    )
    return summary


def main() -> None:
    """Read the CSV, print and persist the recomputed headline summary."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", default="results/ablations.csv")
    parser.add_argument("--out", default="results/headline_summary.json")
    args = parser.parse_args()
    summary = summarize(load_rows(args.csv))
    json_dump(summary, args.out)
    for key, value in summary.items():
        if not key.endswith("headline"):
            print(f"{key:42s} {value}")
    print()
    print(summary["headline"])
    print(summary["int8_headline"])
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
