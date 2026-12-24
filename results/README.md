# Results artifacts

This folder holds the run with seed 42 on Oxford-IIIT Pet. `seeds/43` and `seeds/44` hold the same files for the other
seeds, without timings, which were only taken on the idle machine. `scripts/run_seeds.sh` makes all of them and
`scripts/run_gpu.py` makes `gpu_latency.json`. Don't edit them by hand.

Common conventions:

- Sizes are mebibytes (MB = 1024² bytes), computed analytically from parameter dtypes unless the
  artifact is an ONNX file (then file size is reported).
- `multi_task_score = mean(seg_miou, cls_top1, binary_f1)`, all in [0, 1].
- Signed deltas are `candidate - reference`; negative means the candidate is worse.
- `p50_ms`, `p95_ms`, `p99_ms` are single-image wall-clock latencies in milliseconds.
- INT4 is simulated (rounded weights in FP32 math) except in `gpu_latency.json` and the `onnxruntime_int4` row of
  `latency.json`, which use real INT4 kernels.

---

## `dataset_report.json`

Produced by `scripts/make_dataset_report.py`.

| Field | Meaning |
|---|---|
| `source` | Dataset actually used (`synthetic-road-scene` or `oxford-iiit-pet`). |
| `reason` | Why that source was selected. |
| `splits` | `{train, val, test}` sample counts. |
| `batches` | `{train, val, test}` dataloader batch counts at `config.batch_size`. |
| `num_classes`, `seg_classes` | 37-way scene/breed head and 3-class trimap. |
| `class_balance_train` | Length-37 list of per-class training counts. |
| `nonempty_class_count` | Number of classes with at least one training sample. |
| `seed` | Data/config seed. |
| `config` | Full resolved `Config` dictionary. |
| `notes`, `download_error` | Human notes and the caught Pet error, if any. |

## `baselines.json`

Produced/merged by `scripts/train_baseline.py` (one role per invocation).

| Field | Meaning |
|---|---|
| `teacher`, `student` | One entry per role. |
| `.params` | Total parameter count. |
| `.size_mb` | FP32 size = parameters × 4 bytes. |
| `.test` | Test metrics: `seg_miou`, `pixel_acc`, `cls_top1`, `binary_f1`, `n_samples`, `multi_task_score`. |
| `.train_time_s` | Wall-clock training time for the best-checkpoint run. |
| `.best_epoch`, `.best_val_score` | Selected epoch and validation score. |
| `.checkpoint` | Path to the (gitignored) checkpoint. |
| `.config` | Model/training hyper-parameters. |
| `.dataset_source`, `.n_train`, `.n_test` | Data provenance. |
| `comparison` | Student-minus-teacher score delta and teacher/student size ratio. |

## `ptq_results.json`

Produced by `scripts/run_ptq.py` for both roles.

| Field | Meaning |
|---|---|
| `dataset_source`, `splits`, `seed`, `device` | Run provenance. |
| `fold_tolerance` | LayerNorm/BN folding parity threshold (1e-3). |
| `int4_note` | Confirms that INT4 is simulated. |
| `teacher`, `student` | Per-role variant dictionaries. |
| `.variants.fp32` | Reference FP32 metrics/size/parity. |
| `.variants.folded_fp32` | Folded FP32 metrics, size, parity vs FP32. |
| `.variants.ptq_int8` | FX static INT8 metrics, size, parity vs FP32. |
| `.variants.w4_per_tensor` | Simulated INT4 per-tensor weights. |
| `.variants.w4_per_channel` | Simulated INT4 per-channel weights. |
| `.variants.*.metrics` | Full test metrics (same keys as `evaluate`). |
| `.variants.*.size_bytes`, `.size_mb` | Analytic size (INT4 weights counted at 4 bits). |
| `.variants.*.compression_ratio` | FP32 size divided by variant size. |
| `.variants.*.parity_vs_fp32` | Per-head `max_abs_err`, `mean_abs_err`, `cosine_sim`, `rel_l2`, `n_elements`, plus `overall`. |
| `.variants.*.regression_vs_fp32` | Signed per-task deltas vs FP32. |
| `.variants.*.kind`, `.scheme`, `.simulated` | Quantization metadata. |
| `.fold_parity`, `.folding_pass` | Folded-FP32 parity values and threshold result. |

## `folding_parity.json`

Produced by `scripts/run_ptq.py`.

| Field | Meaning |
|---|---|
| `tolerance` | 1e-3 max-abs-error threshold. |
| `cases.teacher`, `cases.student` | `max_abs_err`, `per_head` errors, `pass`, tolerance. |
| `max_abs_err` | Worst error over roles. |
| `all_pass` | Boolean. |

## `ablations.csv` and `ablations.json`

Produced by `scripts/run_ablations.py`; one CSV row per configuration (IDs 1–9).

CSV columns: identity (`id`, `name`, `family`, `precision`, `distillation`, `w_bits`, `a_bits`,
`scheme`), metrics (`seg_miou`, `pixel_acc`, `cls_top1`, `binary_f1`, `multi_task_score`),
size (`size_bytes`, `size_mb`, `compression_ratio`), `params`, `train_time_s`,
`teacher_multi_task_score`, signed `delta_*` fields, `epochs_run`, `initialization`, `simulated`,
and `notes`.

`ablations.json` additionally contains `teacher_metrics`, `fp32_student_size_mb`,
`epochs_fp32`, `epochs_qat`, `feature_mapping`, and the full `rows` list.

Rows 2–4 are FP32 students trained from scratch with logit KD, feature matching, or both.
Rows 5–9 are QAT models trained from scratch with the same epoch budget; INT8 is converted with
`convert_fx`, INT4 remains simulated. Row 1 is the Step-2 student checkpoint.

## `ablation_seeds.json`

Produced by `scripts/summarize_seeds.py` from all three seeds.

| Field | Meaning |
|---|---|
| `teacher`, `rows` | Mean and standard deviation of every metric. |
| `changes` | Score difference in points between two variants of the same seed: the mean and each seed. |

## `gpu_latency.json`

Produced by `scripts/run_gpu.py`: test metrics, latency, throughput and file size of the teacher and the student in
PyTorch, torchao, bitsandbytes and TensorRT.

## `qlora_results.json`

Produced by `scripts/run_qlora.py`.

| Field | Meaning |
|---|---|
| `base_precision` | INT4 weights per-channel (simulated), FP32 activations. |
| `distillation` | Dual feature + logit KD during adapter training. |
| `fold_tolerance` | `metric_abs_delta` = 0.02; `logit_max_abs_err` = 5.0. |
| `teacher_metrics` | Teacher reference. |
| `runs[]` | One entry per rank. |
| `.base.metrics`, `.base.size_mb` | Frozen INT4 base before adapters. |
| `.adapters.trainable_params`, `.total_params`, `.trainable_percent`, `.lora_params` | Trainable footprint. |
| `.fine_tune` | Epochs, time, best epoch/validation score. |
| `.adapted_unfolded.metrics`, `.size_mb` | After adapter fine-tuning, before folding. |
| `.folded.metrics`, `.size_mb` | After merging and INT4 re-quantization. |
| `.fold_parity` | Per-head max/mean error, cosine, rel-L2. |
| `.metric_delta_after_folding` | Folded minus unfolded metrics. |
| `.zero_overhead` | `params`, `num_modules`, `ops`, `structure_identical` versus the unadapted base. |
| `.recovery_vs_teacher` | `(folded − base) / (teacher − base)`. |
| `all_fold_pass` | Every rank passed metric/logit tolerances. |

## `latency.json`

Produced by `scripts/run_bench.py`.

| Field | Meaning |
|---|---|
| `torch_version`, `torch_threads`, `device`, `warmup`, `iters`, `batch_size` | Benchmark protocol. |
| `variants.<name>.p50_ms`, `.p95_ms`, `.p99_ms`, `.mean_ms`, `.std_ms` | Single-image timings. |
| `.img_per_s`, `.batch_p50_ms`, `.batch_size` | Batched throughput. |
| `.size_mb`, `.metrics`, `.multi_task_score` | Size and matched accuracy. |
| `.accuracy_per_ms` | `multi_task_score / p50_ms`. |
| `.speedup_vs_fp32` | PyTorch FP32 p50 divided by variant p50. |
| `.note` | Variant description/skip reason. |
| `.onnx_parity_vs_pytorch` | ONNX FP32 vs PyTorch max/mean error (ORT FP32 entry). |
| `lora_overhead` | Unfolded/folded/base p50, overhead in ms and %, fold-vs-base delta, structural fingerprint. |
| `tensorrt` | `available`, `skipped`, `reason`, `version`. |
| `notes` | Simulation caveat. |

## `jax_parity.json`

Produced by `scripts/jax_parity.py`.

| Field | Meaning |
|---|---|
| `available`, `skipped`, `reason` | Clean-skip record if JAX/Flax cannot import. |
| `jax_version`, `flax_version`, `device`, `n_images` | Runtime provenance. |
| `fp32`, `int4` | Per-head `max_abs_err`, `mean_abs_err`, `cosine_sim`, `rel_l2`, plus `overall` (`max_abs_err`, `mean_abs_err`, `min_cosine_sim`). |
| `tolerances` | FP32 2e-4, INT4 5e-3. |
| `fp32_pass`, `int4_pass`, `pass` | Threshold results. |
| `notes` | Architecture/scale-sharing note. |

## Markdown tables and plots

- `ablation_table.md` — the 9-row ablation table, generated by `run_ablations.py`.
- `latency_table.md` — the latency/throughput table and LoRA overhead, generated by `run_bench.py`.
- `../artifacts/plots/ablation.png` — multi-task score and per-task deltas by configuration.
- `../artifacts/plots/pareto.png` — accuracy vs p50 latency for every benchmarked variant.
