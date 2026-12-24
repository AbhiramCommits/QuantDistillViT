"""Evaluate FP32, folded-FP32, PTQ-INT8 and simulated INT4 variants."""

from __future__ import annotations

import argparse
import logging
import sys
import traceback
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from quantdistillvit.data import get_dataloaders  # noqa: E402
from quantdistillvit.metrics import evaluate, per_task_regression  # noqa: E402
from quantdistillvit.quant import (  # noqa: E402
    apply_weight_only_quant,
    compression_ratio,
    export_weight_scales,
    fold_norms,
    int8_backend,
    model_size_bytes_variant,
    parity_report,
    ptq_int8,
)
from quantdistillvit.train import load_checkpoint  # noqa: E402
from quantdistillvit.utils import checkpoint_dir, human_mb, json_dump, set_seed  # noqa: E402

warnings.filterwarnings("ignore", category=DeprecationWarning)
LOGGER = logging.getLogger(__name__)
FOLD_TOLERANCE = 1e-3


def build_variants(model, cfg, loaders):
    """Create all quantized variants and return ``(variants, metadata)``."""
    folded = fold_norms(model)
    variants = {"fp32": model, "folded_fp32": folded}
    meta = {
        "fp32": {"kind": "float32"},
        "folded_fp32": {"kind": "float32", "folding": "layernorm-affine+conv-bn"},
    }
    try:
        ptq = ptq_int8(folded, loaders["train"], n_batches=8)
        variants["ptq_int8"] = ptq
        meta["ptq_int8"] = {"kind": "fx-static-int8", "backend": int8_backend()}
    except Exception as exc:  # pragma: no cover - platform dependent
        LOGGER.warning("PTQ-INT8 failed and was skipped: %s", exc)
        meta["ptq_int8"] = {"kind": "skipped", "error": f"{type(exc).__name__}: {exc}"}

    for name, scheme in (
        ("w4_per_tensor", "per_tensor_symmetric"),
        ("w4_per_channel", "per_channel_symmetric"),
    ):
        variants[name] = apply_weight_only_quant(folded, bits=4, scheme=scheme)
        meta[name] = {
            "kind": "simulated-weight-only-int4",
            "scheme": scheme,
            "activations": "float32",
            "note": "INT4 CPU kernels are not available in stock PyTorch; weights are fake-quantised.",
        }
    return variants, meta


def run_role(role: str, loaders, device: str = "cpu", max_batches: int = 4) -> dict:
    """Evaluate every variant for one checkpoint role."""
    model, cfg, payload = load_checkpoint(checkpoint_dir() / f"{role}.pt")
    model.eval()
    variants, meta = build_variants(model, cfg, loaders)
    ref_metrics = evaluate(variants["fp32"], loaders["test"], device)
    fp32_bytes = model_size_bytes_variant(variants["fp32"])
    results: dict = {}
    for name, variant in variants.items():
        if meta[name]["kind"] == "skipped":
            results[name] = meta[name]
            continue
        metrics = evaluate(variant, loaders["test"], device)
        size_bytes = model_size_bytes_variant(
            variant, bits=4 if name.startswith("w4_") else None
        )
        parity = parity_report(
            variants["fp32"], variant, loaders["test"], max_batches=max_batches, device=device
        )
        entry = {
            **meta[name],
            "params": sum(p.numel() for p in variant.parameters()),
            "metrics": metrics,
            "size_bytes": size_bytes,
            "size_mb": human_mb(size_bytes),
            "compression_ratio": compression_ratio(fp32_bytes, size_bytes),
            "parity_vs_fp32": parity,
            "regression_vs_fp32": per_task_regression(ref_metrics, metrics),
        }
        if name.startswith("w4_"):
            entry["size_mb_effective"] = round(
                sum(p.numel() for p in variant.parameters()) * 4 / 8 / (1024 * 1024), 4
            )
        results[name] = entry
        LOGGER.info(
            "%s/%s score=%.4f size=%s MB parity_max=%.3g",
            role,
            name,
            metrics["multi_task_score"],
            entry["size_mb"],
            parity["overall"]["max_abs_err"],
        )
    fold_parity = results["folded_fp32"]["parity_vs_fp32"]
    return {
        "params": sum(p.numel() for p in model.parameters()),
        "checkpoint": str(checkpoint_dir() / f"{role}.pt"),
        "config": {
            "dim": cfg.dim,
            "depth": cfg.depth,
            "heads": cfg.heads,
            "seed": cfg.seed,
        },
        "fp32_size_bytes": fp32_bytes,
        "fp32_metrics": ref_metrics,
        "variants": results,
        "fold_parity": fold_parity,
        "folding_pass": bool(fold_parity["overall"]["max_abs_err"] < FOLD_TOLERANCE),
        "fold_tolerance": FOLD_TOLERANCE,
    }


def main() -> None:
    """Run PTQ for teacher and student, write results JSONs and scales."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--out", default="results/ptq_results.json")
    parser.add_argument("--folding-out", default="results/folding_parity.json")
    parser.add_argument("--max-test", type=int, default=None)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    _, cfg_t, _ = load_checkpoint(checkpoint_dir() / "teacher.pt")
    cfg = cfg_t.with_overrides(
        synthetic=args.synthetic or cfg_t.synthetic,
        max_test=args.max_test if args.max_test is not None else cfg_t.max_test,
        device=args.device,
    )
    set_seed(cfg.seed)
    loaders = get_dataloaders(cfg)

    payload: dict = {
        "dataset_source": loaders["info"]["source"],
        "splits": loaders["info"]["splits"],
        "seed": cfg.seed,
        "device": args.device,
        "fold_tolerance": FOLD_TOLERANCE,
        "int4_note": "INT4 weights are simulated fake-quant; no native INT4 CPU kernel is used.",
    }
    folding: dict = {"tolerance": FOLD_TOLERANCE, "cases": {}}
    for role in ("teacher", "student"):
        try:
            role_result = run_role(role, loaders, args.device)
        except Exception as exc:  # pragma: no cover
            LOGGER.error("role %s failed: %s", role, exc)
            traceback.print_exc()
            payload[role] = {"error": f"{type(exc).__name__}: {exc}"}
            continue
        payload[role] = role_result
        folding["cases"][role] = {
            "max_abs_err": role_result["fold_parity"]["overall"]["max_abs_err"],
            "per_head": {k: v for k, v in role_result["fold_parity"].items() if k != "overall"},
            "pass": role_result["folding_pass"],
            "tolerance": FOLD_TOLERANCE,
        }
        role_model, _, _ = load_checkpoint(checkpoint_dir() / f"{role}.pt")
        export_weight_scales(
            fold_norms(role_model),
            f"artifacts/quant_scales_{role}_int4.npz",
            bits=4,
            scheme="per_channel_symmetric",
        )

    folding["all_pass"] = all(case["pass"] for case in folding["cases"].values())
    folding["max_abs_err"] = max(
        case["max_abs_err"] for case in folding["cases"].values()
    )
    json_dump(payload, args.out)
    json_dump(folding, args.folding_out)
    print(
        f"folding parity max_abs_err={folding['max_abs_err']:.3g} "
        f"(tolerance {FOLD_TOLERANCE}) pass={folding['all_pass']}"
    )
    for role in ("teacher", "student"):
        if "variants" in payload.get(role, {}):
            variants = payload[role]["variants"]
            print(
                f"{role}: fp32={variants['fp32']['metrics']['multi_task_score']:.4f} "
                f"ptq_int8={variants.get('ptq_int8', {}).get('metrics', {}).get('multi_task_score', float('nan')):.4f} "
                f"w4_pc={variants['w4_per_channel']['metrics']['multi_task_score']:.4f} "
                f"size {variants['fp32']['size_mb']} -> {variants['ptq_int8']['size_mb']} MB"
            )
    print(f"wrote {args.out} and {args.folding_out}")


if __name__ == "__main__":
    main()
