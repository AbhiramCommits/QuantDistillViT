"""Generate and persist the dataset report (source, splits, class balance)."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from quantdistillvit.config import load_config  # noqa: E402
from quantdistillvit.data import get_dataloaders  # noqa: E402
from quantdistillvit.utils import ensure_dir, json_dump  # noqa: E402


def main() -> None:
    """Load the configured dataset, print a report and write JSON artifacts."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--out", default="results/dataset_report.json")
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--synthetic", action="store_true", help="force synthetic dataset")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    cfg = load_config(args.config, batch_size=args.batch_size, synthetic=args.synthetic or None)
    loaders = get_dataloaders(cfg)
    info = loaders["info"]

    report = {
        "config": cfg.to_dict(),
        "source": info["source"],
        "reason": info["reason"],
        "splits": info["splits"],
        "num_classes": info["num_classes"],
        "seg_classes": info["seg_classes"],
        "class_balance_train": info["class_balance_train"],
        "nonempty_class_count": int(sum(1 for c in info["class_balance_train"] if c > 0)),
        "seed": info["seed"],
        "notes": info["notes"],
        "batches": {split: len(loaders[split]) for split in ("train", "val", "test")},
    }
    if "download_error" in info:
        report["download_error"] = info["download_error"]

    json_dump(report, args.out)
    ensure_dir("artifacts")
    json_dump(info, "artifacts/dataset_source.json")

    print(f"dataset source : {report['source']}")
    print(f"reason         : {report['reason']}")
    print(f"splits         : {report['splits']}")
    print(f"batches        : {report['batches']} (batch_size={cfg.batch_size})")
    print(f"classes        : {report['num_classes']} cls, {report['seg_classes']} seg")
    print(
        "class balance  : "
        f"{report['nonempty_class_count']}/{report['num_classes']} non-empty train classes, "
        f"min={min(report['class_balance_train'])}, max={max(report['class_balance_train'])}"
    )
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
