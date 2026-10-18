"""Compare the PyTorch student against the Flax reference (FP32 and INT4)."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from quantdistillvit.config import load_config  # noqa: E402
from quantdistillvit.data import get_dataloaders  # noqa: E402
from quantdistillvit.quant import (  # noqa: E402
    apply_weight_only_quant,
    fold_norms,
    quantize_weight,
)
from quantdistillvit.train import load_checkpoint  # noqa: E402
from quantdistillvit.utils import checkpoint_dir, json_dump, set_seed  # noqa: E402

LOGGER = logging.getLogger(__name__)
TOLERANCES = {"fp32_max_abs_err": 2e-4, "int4_max_abs_err": 5e-3}


def _head_metrics(ref: np.ndarray, cand: np.ndarray) -> dict[str, float]:
    err = cand.astype(np.float64) - ref.astype(np.float64)
    ref_flat = ref.reshape(-1).astype(np.float64)
    cand_flat = cand.reshape(-1).astype(np.float64)
    cosine = float(
        np.dot(ref_flat, cand_flat)
        / (np.linalg.norm(ref_flat) * np.linalg.norm(cand_flat) + 1e-12)
    )
    return {
        "max_abs_err": float(np.abs(err).max()),
        "mean_abs_err": float(np.abs(err).mean()),
        "cosine_sim": cosine,
        "rel_l2": float(np.linalg.norm(err) / (np.linalg.norm(ref_flat) + 1e-12)),
    }


def _compare(torch_model, jax_params, batches, cfg) -> dict:
    from quantdistillvit.jax_ref import apply_model

    heads = ("seg", "cls", "binary")
    refs = {head: [] for head in heads}
    cands = {head: [] for head in heads}
    with torch.no_grad():
        for images in batches:
            out = torch_model(images)
            jax_out = apply_model(jax_params, images.numpy().transpose(0, 2, 3, 1), cfg)
            for head, value in zip(heads, jax_out, strict=True):
                refs[head].append(out[head].numpy())
                cands[head].append(value)
    report = {}
    for head in heads:
        report[head] = _head_metrics(np.concatenate(refs[head]), np.concatenate(cands[head]))
    report["overall"] = {
        "max_abs_err": max(report[head]["max_abs_err"] for head in heads),
        "mean_abs_err": float(np.mean([report[head]["mean_abs_err"] for head in heads])),
        "min_cosine_sim": min(report[head]["cosine_sim"] for head in heads),
    }
    return report


def main() -> None:
    """Run FP32 and INT4 PyTorch-vs-Flax parity and write results JSON."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--batches", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--out", default="results/jax_parity.json")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    try:
        import flax
        import jax
    except Exception as exc:
        message = f"JAX/Flax unavailable ({type(exc).__name__}: {exc}); parity skipped cleanly."
        LOGGER.warning(message)
        json_dump(
            {"available": False, "skipped": True, "reason": message, "pass": False},
            args.out,
        )
        print(message)
        return

    from quantdistillvit.jax_ref import convert_state_dict

    base_cfg = load_config(args.config)
    student, ckpt_cfg, _ = load_checkpoint(checkpoint_dir() / "student.pt")
    cfg = ckpt_cfg.with_overrides(
        synthetic=args.synthetic or base_cfg.synthetic or ckpt_cfg.synthetic,
        seed=base_cfg.seed,
    )
    set_seed(cfg.seed)
    loaders = get_dataloaders(cfg)
    folded = fold_norms(student)
    state_dict = folded.state_dict()

    batches = []
    for index, batch in enumerate(loaders["test"]):
        if index >= args.batches:
            break
        batches.append(batch["image"][: args.batch_size])

    # Export the exact per-channel scales used by quantize_weight.
    scales: dict[str, np.ndarray] = {}
    for name, module in folded.named_modules():
        if isinstance(module, (torch.nn.Linear, torch.nn.Conv2d)):
            _, scale = quantize_weight(module.weight.detach(), bits=4, scheme="per_channel_symmetric")
            scales[name.replace(".", "/")] = scale.numpy()
    np.savez("artifacts/quant_scales_student_int4_jax.npz", **scales)

    fp32_params = convert_state_dict(state_dict, cfg)
    int4_params = convert_state_dict(state_dict, cfg, scales=scales)
    int4_torch = apply_weight_only_quant(folded, bits=4, scheme="per_channel_symmetric")

    fp32_report = _compare(folded, fp32_params, batches, cfg)
    int4_report = _compare(int4_torch, int4_params, batches, cfg)
    fp32_pass = fp32_report["overall"]["max_abs_err"] < TOLERANCES["fp32_max_abs_err"]
    int4_pass = int4_report["overall"]["max_abs_err"] < TOLERANCES["int4_max_abs_err"]
    payload = {
        "available": True,
        "skipped": False,
        "jax_version": jax.__version__,
        "flax_version": flax.__version__,
        "dataset_source": loaders["info"]["source"],
        "seed": cfg.seed,
        "n_images": int(sum(batch.shape[0] for batch in batches)),
        "device": jax.devices()[0].platform,
        "fp32": fp32_report,
        "int4": int4_report,
        "tolerances": TOLERANCES,
        "fp32_pass": bool(fp32_pass),
        "int4_pass": bool(int4_pass),
        "pass": bool(fp32_pass and int4_pass),
        "notes": (
            "Flax mirrors pre-LN blocks, explicit attention, exact GELU and "
            "PyTorch-compatible bilinear upsampling. INT4 uses the same per-channel "
            "scales exported by quantize_weight."
        ),
    }
    json_dump(payload, args.out)
    print(
        f"JAX/Flax {jax.__version__} parity on {payload['n_images']} images: "
        f"FP32 max_err={fp32_report['overall']['max_abs_err']:.3g} "
        f"(tol {TOLERANCES['fp32_max_abs_err']:.1g}), "
        f"INT4 max_err={int4_report['overall']['max_abs_err']:.3g} "
        f"(tol {TOLERANCES['int4_max_abs_err']:.1g}), pass={payload['pass']}"
    )
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
