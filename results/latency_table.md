# Latency and throughput

Dataset `synthetic-road-scene`, seed 42; 20 warmup + 200 timed single-image runs, batch size 8 for throughput. CPU timings include framework overhead.

| Variant | p50 (ms) | p95 (ms) | p99 (ms) | img/s (batch) | Size (MB) | Score | Acc/ms | Speedup | Note |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| pytorch_fp32 | 0.993 | 1.080 | 1.155 | 2420.0 | 1.817 | 0.6147 | 0.6193 | 1.00x | PyTorch eager FP32 (folded) |
| pytorch_int8 | 1.790 | 2.115 | 3.447 | 1530.0 | 0.473 | 0.6147 | 0.3434 | 0.55x | FX graph-mode static INT8 (QNNPACK), 8-bit calibration |
| pytorch_int4 | 1.030 | 1.356 | 2.191 | 2091.1 | 0.279 | 0.6032 | 0.5854 | 0.96x | Weight-only INT4 per-channel (simulated; FP32 activations) |
| onnxruntime_fp32 | 0.397 | 0.806 | 1.090 | 2743.7 | 1.849 | 0.6147 | 1.5497 | 2.50x | ONNX Runtime FP32 (CPUExecutionProvider) |
| onnxruntime_int8 | 0.561 | 0.600 | 0.666 | 2823.6 | 0.619 | 0.6147 | 1.0955 | 1.77x | ONNX Runtime static QDQ INT8 |
| pytorch_int4_lora_unfolded | 1.440 | 1.831 | 2.790 | 1646.7 | 0.467 | 0.6032 | 0.4189 | 0.69x | INT4 base + r=8 LoRA adapters (B=0 init, update arithmetic still executed) |
| pytorch_int4_lora_folded | 1.032 | 1.512 | 3.469 | 2326.2 | 0.279 | 0.6032 | 0.5843 | 0.96x | Adapters merged and re-quantized; identical module/param/op count to INT4 base |
| tensorrt | skipped | — | — | — | — | — | — | — | TensorRT not importable (ModuleNotFoundError: No module named 'tensorrt'); skipped cleanly. |

## LoRA adapter overhead

- Unfolded r=8 adapters: 1.440 ms p50
- Folded adapters: 1.032 ms p50
- Measured overhead: +0.408 ms (+39.48%)
- Folded vs un-adapted INT4 base: +0.002 ms (measurement noise; structure identical)
- Folded structure/params/ops match un-adapted INT4 base: {'params': 476298, 'num_modules': 48, 'ops': 135, 'structure_identical': True}
