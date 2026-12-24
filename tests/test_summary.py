"""The seed summary compares each change with the same seed, not with an average."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from summarize_seeds import COMPARISONS, METRICS, summarize  # noqa: E402


def _run(seed: int, reference: float, gain: float) -> tuple[dict, dict[str, dict]]:
    names = {name for _, *pair in COMPARISONS for name in pair}
    rows = {name: dict.fromkeys(METRICS, reference) for name in names}
    rows["student_fp32_logit_kd"] = dict.fromkeys(METRICS, reference + gain)
    header = {"dataset_source": "test", "seed": seed, "teacher_metrics": dict.fromkeys(METRICS, 0.5)}
    return header, rows


def test_changes_are_paired_by_seed():
    summary = summarize([_run(1, 0.40, 0.01), _run(2, 0.50, 0.03)])
    change = summary["changes"]["logit distillation"]
    assert change == {"mean_points": 2.0, "points_per_seed": [1.0, 3.0]}
    assert summary["changes"]["both distillations"]["points_per_seed"] == [0.0, 0.0]
    assert summary["seeds"] == [1, 2]
    assert summary["rows"]["student_fp32_task"]["multi_task_score"]["mean"] == pytest.approx(0.45)
