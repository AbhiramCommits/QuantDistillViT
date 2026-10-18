# QuantDistillViT

**INT8/INT4 quantization + dual-level distillation + QLoRA for a multi-task perception ViT.**

QuantDistillViT compresses a shared-backbone Vision Transformer that simultaneously predicts a
3-class semantic-segmentation mask, a 37-way scene/breed class, and a binary object/species
label — the kind of multi-head perception model that has to fit a latency and power budget on an
autonomous vehicle. The repo implements post-training quantization (PTQ) at INT8, custom INT4
weight fake-quantization, quantization-aware training (QAT), dual-level knowledge distillation
(hidden-state feature matching plus per-head logit KL), static LayerNorm/Conv-BatchNorm folding
with numerical parity checks, and a QLoRA-style path that fine-tunes low-rank adapters on a frozen
INT4 base and folds them back with **verified zero structural overhead**. It also exports ONNX,
benchmarks p50/p95/p99 latency and throughput, and includes a Flax port for cross-framework parity.
Every reported number below was produced by the code in this repository and is traceable to
`results/*.json|csv`; nothing is hand-typed.

---

## 1. What it does

The project treats compression as a full pipeline rather than a single trick. **PTQ** gives a
strong, cheap INT8 baseline. **QAT with INT8/INT4 fake quantization** lets the student adapt to
low-precision weights, which matters most at 4 bits where post-training rounding costs several
accuracy points. **Dual-level distillation** transfers both the teacher's intermediate visual
representations and its per-task output distributions, which is important because the three heads
have very different label geometries (dense per-pixel, 37-way, binary). **Norm/scale folding**
removes LayerNorm affine and Conv-BatchNorm parameters before quantization so that deployment
graphs are simpler and folding is numerically verified. **QLoRA** enables task adaptation on a
frozen quantized base with a tiny trainable footprint; **adapter folding** merges the low-rank
delta back into the quantized weights so inference has exactly the same module count, parameter
count and FX op count as the un-adapted base — no extra latency at deployment. Finally, **ONNX /
ONNX Runtime INT8** and **p50/p95/p99 latency** measurements turn accuracy into an
accuracy-per-millisecond decision, and a **JAX/Flax** reference checks that the PyTorch numerics
are not an artifact of one framework.

---

## 2. Architecture

```
Oxford-IIIT Pet  ──fallback──►  synthetic road scenes
        │
        ▼
  FP32 teacher (192d / 6 blocks)
        │
        ├──────────────► FP32 student baseline (96d / 4 blocks)
        │
        ▼
  dual-level distillation
  (block feature MSE + per-head logit KL)
        │
        ├──► PTQ INT8 (FX, QNNPACK)
        ├──► QAT INT8 per-tensor / per-channel
        └──► QAT INT4 weights / INT8 activations (simulated)
                 │
                 ▼
        frozen INT4 student base
                 │
                 ▼
        LoRA adapters (r=4, r=8) on qkv/proj/fc1/fc2
                 │
                 ▼
        adapter folding → re-quantize merged weights
        (assert identical modules / params / FX ops)
                 │
                 ▼
        ONNX export → ONNX Runtime static QDQ INT8
                 │
                 ▼
        latency p50/p95/p99, img/s, accuracy-per-ms
                 │
                 ▼
        JAX/Flax mirror ← same per-channel INT4 scales
```

### Package modules (`quantdistillvit/`)

| Module | Responsibility |
|---|---|
| `config.py` | `Config` dataclass (image 64, patch 8, dim/depth/heads, batch, LR, epochs, device, loss and distillation weights), YAML loading and CLI overrides. |
| `data.py` | Three-task Oxford-IIIT Pet loader and a deterministic procedural road-scene fallback (gradient backgrounds, vehicle rectangles, pedestrian ellipses); returns image/seg/cls/binary dictionaries and source metadata. |
| `model.py` | `MultiTaskViT` with conv patch embedding, learnable position embeddings, pre-LN Transformer blocks, `forward_features(..., return_hidden=True)`, `forward_with_hidden`, and segmentation / 37-way / binary heads. Includes `student_cfg()` (96d/4L) and `teacher_cfg()` (192d/6L). |
| `metrics.py` | `seg_miou`, `pixel_acc`, `cls_top1`, `binary_f1`, `evaluate` (adds `multi_task_score` = mean of mIoU, top-1, F1), and signed `per_task_regression`. |
| `train.py` | Multi-task cross-entropy, AdamW, cosine schedule, gradient clipping, per-epoch validation, best-checkpoint saving, JSONL logs, and optional distillation hooks. |
| `quant.py` | `fold_norms` (float64 folding of LayerNorm affine and Conv+BN), `quantize_weight` (8/4-bit symmetric and affine, per-tensor/per-channel), `apply_weight_only_quant`, FX `ptq_int8`, `parity_report`, size accounting, scale export. |
| `distill.py` | `FeatureMatchingLoss` (learned projection, student block `i` → teacher block `round(i·Nt/Ns)`, L2-normalized MSE), `LogitKDLoss` (per-head temperature-scaled KL), and `DualDistillLoss`. |
| `qat.py` | FX `prepare_qat_fx` with custom 8/4-bit weight fake-quant and 8-bit activation fake-quant; INT4 is kept as simulated fake-quant, INT8 is converted to deployable quantized ops; forward hooks recover block hidden states from the flattened FX graph for feature distillation. |
| `lora.py` | `LoRALinear`, `inject_lora`, trainable-parameter accounting, `fold_lora` (merge + re-quantize), and `assert_zero_overhead` comparing structure, parameter count and FX op count. |
| `bench.py` | Percentile/timing helpers, PyTorch and ONNX Runtime benchmarks, ONNX export, static QDQ INT8 quantization, and TensorRT detection with clean skip. |
| `jax_ref.py` | Flax mirror of the ViT (pre-LN, explicit attention, exact GELU, PyTorch-compatible bilinear resize), PyTorch→Flax weight converter, and shared-scale INT4 fake-quantized inference. |
| `utils.py` | Seed control, timers, JSON serialization, parameter/size accounting, device sync, checkpoint-directory override. |

### Scripts (`scripts/`)

| Script | Output |
|---|---|
| `make_dataset_report.py` | `results/dataset_report.json` — source actually used, split sizes, class balance. |
| `train_baseline.py` | `artifacts/ckpt/{teacher,student}.pt`, updates `results/baselines.json`. |
| `run_ptq.py` | `results/ptq_results.json`, `results/folding_parity.json` for FP32 → folded → PTQ INT8 → INT4 per-tensor/per-channel. |
| `run_ablations.py` | `results/ablations.csv`, `results/ablations.json`, `results/ablation_table.md`, `artifacts/plots/ablation.png` for all 9 configurations. |
| `summarize.py` | `results/headline_summary.json`; recomputes recovery fractions from the CSV. |
| `run_qlora.py` | `results/qlora_results.json` for r=4 and r=8, including fold parity and recovery. |
| `run_bench.py` | `results/latency.json`, `results/latency_table.md`, `artifacts/plots/pareto.png`. |
| `jax_parity.py` | `results/jax_parity.json` (or a clean skip record if JAX is unavailable). |
| `run_all.py` | Full pipeline; `--smoke` runs 1 epoch on tiny splits into `artifacts/smoke/`. |

---

## 3. How to run

Tested with **Python 3.11.14**, **PyTorch 2.14.0**, **torchvision 0.29.1**, **ONNX 1.19.1**,
**ONNX Runtime 1.23.2**, **JAX 0.7.2**, **Flax 0.11.2** on **macOS 27.0.1, Apple M3, 16 GB RAM,
8 CPU cores** (PyTorch used 4 threads). No GPU is required.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
# On macOS/Linux CPU, installing torch first keeps the wheel CPU-only:
pip install torch==2.14.0 torchvision==0.29.1
pip install -r requirements.txt

# Full study (dataset -> baselines -> PTQ -> ablations -> QLoRA -> bench -> JAX parity)
python scripts/run_all.py --synthetic

# Quick CI-sized run (1 epoch, 64/32/32 samples, writes artifacts/smoke/)
python scripts/run_all.py --smoke

# Individual stages
python scripts/make_dataset_report.py --synthetic
python scripts/train_baseline.py --role teacher --epochs 20 --synthetic
python scripts/train_baseline.py --role student --epochs 12 --synthetic
python scripts/run_ptq.py --synthetic
python scripts/run_ablations.py --synthetic
python scripts/summarize.py
python scripts/run_qlora.py --synthetic --epochs 3
python scripts/run_bench.py --synthetic
python scripts/jax_parity.py --synthetic

# Quality gates
pytest -q          # 23 tests
ruff check .       # clean
```

Force the synthetic dataset with `QDV_SYNTHETIC=1` (or `--synthetic`); the Oxford-IIIT Pet path
is attempted automatically otherwise (`download=True`), and any download/decode failure is logged
and falls back to the synthetic data. The reported run used `QDV_SYNTHETIC=1` deliberately.

---

## 4. Results

### Dataset and seeds

- **Source used: `synthetic-road-scene`** (the reported run forced the deterministic fallback;
  the Pet loader remains the primary path). Splits: **train 2048 / val 384 / test 512**; 37-way
  class, 3-class segmentation; 37/37 train classes non-empty (min 1, max 225 samples); seed **42**.
- All models, data generation, ablations, QLoRA and benchmarks use seed **42**. Full JSON:
  `results/dataset_report.json`.
- Input resolution is **64×64**, patch size **8** (64 tokens), CPU only.

### Baselines (test split)

| Model | Params | FP32 size (MB) | mIoU | Top-1 | F1 | Multi-task score | Train time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Teacher 192d/6L | 2,727,402 | 10.4042 | 0.6027 | 0.3340 | 0.9934 | 0.6434 | 159.2 |
| Student 96d/4L | 476,490 | 1.8177 | 0.5321 | 0.3164 | 0.9956 | 0.6147 | 36.1 |

The student is **5.72× smaller** than the teacher and loses **2.87 points** of multi-task score.
Source: `results/baselines.json`.

### PTQ / QAT

All rows are evaluated on the student test split. Deltas are signed and relative to the FP32
teacher. INT4 rows use simulated weight-only fake quantization; size is the effective weight
footprint (INT4 weights, FP32 activations/biases). Compression is relative to the FP32 student
(1.8177 MB).

| Variant | Score | mIoU | Top-1 | F1 | Size (MB) | Compression | Δ mIoU | Δ Top-1 | Δ F1 | Δ score |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FP32 student | 0.6147 | 0.5321 | 0.3164 | 0.9956 | 1.8177 | 1.00× | -0.0706 | -0.0176 | +0.0022 | -0.0287 |
| PTQ INT8 | 0.6156 | 0.5309 | 0.3203 | 0.9956 | 0.4733 | 3.84× | -0.0718 | -0.0137 | +0.0022 | -0.0277 |
| QAT INT8, per-tensor | 0.6025 | 0.5162 | 0.2969 | 0.9945 | 0.4733 | 3.84× | -0.0865 | -0.0371 | +0.0011 | -0.0408 |
| QAT INT8, per-channel | 0.6003 | 0.5111 | 0.2930 | 0.9967 | 0.4733 | 3.84× | -0.0916 | -0.0410 | +0.0033 | -0.0431 |
| QAT INT4W / INT8A, per-channel | 0.6061 | 0.5101 | 0.3125 | 0.9956 | 0.2798 | 6.50× | -0.0926 | -0.0215 | +0.0022 | -0.0373 |

Sources: `results/ptq_results.json` (PTQ) and `results/ablations.csv` rows 1, 5, 6, 8 (QAT).
On this small synthetic task the INT8 PTQ result is essentially lossless, and the simulated
INT4 QAT row is **0.58 points above** the INT8 per-channel QAT row while being **1.69× smaller**
(0.2798 MB vs 0.4733 MB) — but see the limitations about simulated kernels.

### Ablation grid (all 9 configurations)

Signed deltas are relative to the FP32 teacher (score 0.6434). Generated by
`scripts/run_ablations.py` and `scripts/summarize.py`; exact CSV: `results/ablations.csv`.

| # | Config | Precision | Distill | Score | mIoU | Top-1 | F1 | ΔmIoU | ΔTop-1 | ΔF1 | Size (MB) |
|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | student_fp32_task | FP32 | task only | 0.6147 | 0.5321 | 0.3164 | 0.9956 | -0.0706 | -0.0176 | +0.0022 | 1.8177 |
| 2 | student_fp32_logit_kd | FP32 | logit KD | 0.6281 | 0.5344 | 0.3555 | 0.9945 | -0.0683 | +0.0215 | +0.0011 | 1.8177 |
| 3 | student_fp32_feature | FP32 | feature matching | 0.6121 | 0.5232 | 0.3164 | 0.9967 | -0.0795 | -0.0176 | +0.0033 | 1.8177 |
| 4 | student_fp32_dual | FP32 | dual | 0.6319 | 0.5367 | 0.3633 | 0.9956 | -0.0660 | +0.0293 | +0.0022 | 1.8177 |
| 5 | qat_int8_pertensor_task | QAT INT8 | task only | 0.6025 | 0.5162 | 0.2969 | 0.9945 | -0.0865 | -0.0371 | +0.0011 | 0.4733 |
| 6 | qat_int8_perchannel_task | QAT INT8 | task only | 0.6003 | 0.5111 | 0.2930 | 0.9967 | -0.0916 | -0.0410 | +0.0033 | 0.4733 |
| 7 | qat_int8_perchannel_dual | QAT INT8 | dual | 0.6192 | 0.5250 | 0.3359 | 0.9967 | -0.0777 | +0.0020 | +0.0033 | 0.4733 |
| 8 | qat_int4w_int8a_task | QAT INT4W/INT8A | task only | 0.6061 | 0.5101 | 0.3125 | 0.9956 | -0.0926 | -0.0215 | +0.0022 | 0.2798 |
| 9 | qat_int4w_int8a_dual | QAT INT4W/INT8A | dual | 0.6141 | 0.5204 | 0.3262 | 0.9956 | -0.0823 | -0.0078 | +0.0022 | 0.2798 |

**Distillation recovery (computed from the CSV, not by hand):**

- **INT4:** task-only 0.6061 → dual 0.6141, a **+0.80-point** gain that recovers **21.5% of the
  3.73-point INT4 drop** measured against the teacher.
- **INT8 per-channel:** task-only 0.6003 → dual 0.6192, a **+1.89-point** gain that recovers
  **43.9% of the 4.31-point drop**.
- **Separate contributions vs the FP32 baseline (0.6147):** logit KD **+1.34 points**, feature
  matching **−0.26 points**, dual **+1.72 points**. Dual is **+0.37 points** over logit-only and
  **+1.98 points** over feature-only. Feature matching alone did not help on this small dataset,
  but it adds a small consistent gain on top of logit KD.
- Headline JSON: `results/headline_summary.json`.

![Ablation grid](artifacts/plots/ablation.png)

### Latency and throughput

20 warmup + 200 timed single-image runs; batch size 8 for throughput. CPU timings include
framework overhead. Accuracy-per-ms is `multi_task_score / p50_ms`. Source:
`results/latency.json`, `results/latency_table.md`.

| Variant | p50 (ms) | p95 (ms) | p99 (ms) | img/s (batch) | Size (MB) | Score | Acc/ms | Speedup |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| PyTorch FP32 | 1.032 | 1.142 | 1.288 | 2256.9 | 1.817 | 0.6147 | 0.5958 | 1.00× |
| PyTorch INT8 (FX, QNNPACK) | 1.802 | 1.944 | 2.241 | 1326.5 | 0.473 | 0.6147 | 0.3410 | 0.57× |
| PyTorch INT4 (simulated) | 1.006 | 1.082 | 1.173 | 2463.2 | 0.279 | 0.6032 | 0.5994 | 1.03× |
| ONNX Runtime FP32 | 0.552 | 0.699 | 0.947 | 2104.8 | 1.849 | 0.6147 | 1.1130 | 1.87× |
| ONNX Runtime INT8 (QDQ) | 0.786 | 0.854 | 0.917 | 1971.8 | 0.619 | 0.6147 | 0.7817 | 1.31× |
| TensorRT | skipped | — | — | — | — | — | — | — |

**TensorRT was skipped** because `tensorrt` is not importable in this environment
(`ModuleNotFoundError`); the benchmark records the exact reason and exits cleanly.

**LoRA adapter overhead:** an r=8 adapter on the INT4 base measures **1.512 ms p50** before
folding and **0.955 ms p50** after folding — **+0.557 ms (+58.3%)** for the unfolded adapter and
**−0.051 ms** folded-vs-base (measurement noise). Folding is verified structurally: **48 modules,
476,298 parameters, 135 FX ops, identical structure** before and after. ONNX FP32 export matches
PyTorch with max abs error **9.54e-06**.

![Accuracy vs latency](artifacts/plots/pareto.png)

The PyTorch INT8 path is *slower* than PyTorch FP32 on this ARM CPU build (QNNPACK overhead), so
the honest conclusion is that INT8 helps size and ONNX Runtime helps latency here, while this
particular PyTorch INT8 configuration does not. ORT INT8 is 1.31× faster than PyTorch FP32 and
1.42× slower than ORT FP32 at batch 1; the quantized model is 3.0× smaller than ORT FP32.

### QLoRA (frozen INT4 base, dual distillation)

| Rank | Trainable params | Trainable % | INT4 base | Adapted (unfolded) | Folded | Fold max abs err | Δ score after fold | Recovery vs teacher |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4 | 28,650 / 500,874 | 5.72% | 0.6032 | 0.6147 | 0.6106 | 2.9945 | -0.0041 | 18.5% |
| 8 | 53,226 / 525,450 | 10.13% | 0.6032 | 0.6148 | 0.6120 | 2.4650 | -0.0028 | 21.8% |

Both runs pass the folding check (per-task metric delta ≤ 0.02 absolute and logit max abs error
< 5.0). Folding re-quantizes the merged weight to INT4, so it is not bit-identical to the
unfolded adapter — the measured logit error is reported rather than hidden. Full data:
`results/qlora_results.json`.

### Numerical parity

| Check | Max abs error | Mean abs error | Cosine | Tolerance | Pass |
|---|---:|---:|---:|---:|---|
| LayerNorm/BN folding, teacher | 1.72e-05 | — | — | < 1e-3 | ✅ |
| LayerNorm/BN folding, student | 1.55e-05 | — | — | < 1e-3 | ✅ |
| JAX/Flax FP32, all heads | 1.51e-05 | 8.33e-07 | min 0.9999999999997 | < 2e-4 | ✅ |
| JAX/Flax INT4 (shared scales) | 8.82e-06 | 6.59e-07 | min 0.9999999999998 | < 5e-3 | ✅ |

The JAX parity run used 16 test images on the CPU backend. The Flax path consumes the **same
per-channel INT4 scales** exported by `quantize_weight`. Sources:
`results/folding_parity.json`, `results/jax_parity.json`.

---

## 5. Limitations and next steps

- **Synthetic data was used for the reported run.** The Pet loader is implemented and will be
  attempted automatically without `QDV_SYNTHETIC=1`, but these numbers come from procedural
  road scenes. The 37 synthetic classes encode an object's shape/colour/vertical position; they
  are a stand-in for real long-tail automotive classes, not a substitute.
- **64×64 input and a tiny ViT.** This is sized to make the entire study CPU-runnable. Accuracy
  and latency do not transfer directly to 224×224 or larger backbones; the pipeline does.
- **INT4 is simulated** by fake-quantizing weights and dequantizing before each matmul. The INT4
  latency numbers measure that simulated PyTorch path, not a native INT4 kernel. A real
  deployment claim needs a hardware INT4 kernel (e.g. TensorRT-LLM/automotive NPU) and
  end-to-end calibration against the target compiler.
- **PyTorch INT8 was slower than FP32 on this Apple M3 CPU build** (QNNPACK overhead). This is
  reported as measured; it is not evidence that INT8 is intrinsically slower.
- **Single seed, single machine, single run.** Distillation gains are 0.8–1.9 points and QAT
  INT8-vs-INT4 differences are within noise; multi-seed confidence intervals are a natural next
  step. The repo seeds everything (42) for reproducibility, not statistical significance.
- **QLoRA folding is not bit-exact** (logit max error 2.5–3.0) because the merged adapter is
  re-quantized at INT4. The metric delta is within 0.4 points; a production system may prefer
  keeping adapters in higher precision or using an INT4-aware merge.
- **TensorRT was not benchmarked.** It is detected and skipped cleanly. Confirming real-time
  onboard behavior (p99 under sustained load, thermal throttling, power, functional safety)
  requires the target automotive accelerator, not a laptop CPU.

---

## Repository layout

```
configs/default.yaml          # default hyper-parameters
quantdistillvit/              # library modules (see table above)
scripts/                      # thin CLI entrypoints
tests/                        # 23 fast CPU pytest tests
results/                      # committed JSON/CSV/MD against which the README is checked
artifacts/plots/              # committed ablation.png and pareto.png
artifacts/ckpt, logs, onnx/   # ignored checkpoints/logs/exports
.github/workflows/ci.yml      # ruff + pytest + smoke pipeline
```

`results/README.md` documents every artifact's schema and units. Checkpoints and training logs
are intentionally gitignored; all tables and plots are committed.

## License

MIT — see `LICENSE`.
