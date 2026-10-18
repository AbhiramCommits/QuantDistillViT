# Latency and throughput

Dataset `synthetic-road-scene`, seed 42; 20 warmup + 200 timed single-image runs, batch size 8 for throughput. CPU timings include framework overhead.

| Variant | p50 (ms) | p95 (ms) | p99 (ms) | img/s (batch) | Size (MB) | Score | Acc/ms | Speedup | Note |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| pytorch_fp32 | 1.032 | 1.142 | 1.288 | 2256.9 | 1.817 | 0.6147 | 0.5958 | 1.00x | PyTorch eager FP32 (folded) |
| pytorch_int8 | 1.802 | 1.944 | 2.241 | 1326.5 | 0.473 | 0.6147 | 0.3410 | 0.57x | FX graph-mode static INT8 (QNNPACK), 8-bit calibration |
| pytorch_int4 | 1.006 | 1.082 | 1.173 | 2463.2 | 0.279 | 0.6032 | 0.5994 | 1.03x | Weight-only INT4 per-channel (simulated; FP32 activations) |
| onnxruntime_fp32 | 0.552 | 0.699 | 0.947 | 2104.8 | 1.849 | 0.6147 | 1.1130 | 1.87x | ONNX Runtime FP32 (CPUExecutionProvider) |
| onnxruntime_int8 | 0.786 | 0.854 | 0.917 | 1971.8 | 0.619 | 0.6147 | 0.7817 | 1.31x | ONNX Runtime static QDQ INT8 |
| pytorch_int4_lora_unfolded | 1.512 | 1.713 | 2.532 | 1613.9 | 0.467 | 0.6032 | 0.3990 | 0.68x | INT4 base + r=8 LoRA adapters (B=0 init, update arithmetic still executed) |
| pytorch_int4_lora_folded | 0.955 | 1.056 | 1.203 | 2524.1 | 0.279 | 0.6032 | 0.6316 | 1.08x | Adapters merged and re-quantized; identical module/param/op count to INT4 base |
| tensorrt | skipped | — | — | — | — | — | — | — | TensorRT not importable (ModuleNotFoundError: No module named 'tensorrt'); skipped cleanly. |

## LoRA adapter overhead

- Unfolded r=8 adapters: 1.512 ms p50
- Folded adapters: 0.955 ms p50
- Measured overhead: +0.557 ms (+58.28%)
- Folded vs un-adapted INT4 base: -0.051 ms (measurement noise; structure identical)
- Folded structure/params/ops match un-adapted INT4 base: {'params': 476298, 'num_modules': 48, 'ops': 135, 'structure_identical': True}
