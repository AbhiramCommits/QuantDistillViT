# Latency and throughput

Dataset `oxford-iiit-pet`, seed 42; 20 warmup + 200 timed single-image runs, batch size 8 for throughput. CPU timings include framework overhead.

| Variant | p50 (ms) | p95 (ms) | p99 (ms) | img/s (batch) | Size (MB) | Score | Acc/ms | Speedup | Note |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| pytorch_fp32 | 1.876 | 2.408 | 2.873 | 2179.4 | 1.817 | 0.4654 | 0.2481 | 1.00x | PyTorch eager FP32 (folded) |
| pytorch_int8 | 2.909 | 3.021 | 3.055 | 1843.9 | 0.473 | 0.4663 | 0.1603 | 0.64x | FX graph-mode static INT8 (x86), 8 calibration batches |
| pytorch_int4 | 1.886 | 1.972 | 2.019 | 2205.1 | 0.279 | 0.4524 | 0.2399 | 0.99x | Weight-only INT4 per-channel (simulated; FP32 activations) |
| onnxruntime_fp32 | 0.644 | 0.667 | 0.730 | 2926.8 | 1.849 | 0.4654 | 0.7230 | 2.91x | ONNX Runtime FP32 (CPUExecutionProvider) |
| onnxruntime_int8 | 1.202 | 1.335 | 1.570 | 1575.9 | 0.619 | 0.4667 | 0.3883 | 1.56x | ONNX Runtime static QDQ INT8 |
| onnxruntime_int4 | 0.840 | 0.857 | 0.869 | 1853.1 | 0.426 | 0.4677 | 0.5569 | 2.23x | ONNX Runtime MatMulNBits: packed INT4 weights, FP32 activations |
| pytorch_int4_lora_unfolded | 2.824 | 3.217 | 3.371 | 1500.4 | 0.467 | 0.4524 | 0.1602 | 0.66x | INT4 base + r=8 LoRA adapters (B=0 init, update arithmetic still executed) |
| pytorch_int4_lora_folded | 1.780 | 2.074 | 2.175 | 2244.8 | 0.279 | 0.4524 | 0.2541 | 1.05x | Adapters merged and re-quantized; identical module/param/op count to INT4 base |

## LoRA adapter overhead

- Unfolded r=8 adapters: 2.824 ms p50
- Folded adapters: 1.780 ms p50
- Measured overhead: +1.043 ms (+58.60%)
- Folded vs un-adapted INT4 base: -0.105 ms (measurement noise; structure identical)
- Folded structure/params/ops match un-adapted INT4 base: {'params': 476298, 'num_modules': 48, 'ops': 135, 'structure_identical': True}
