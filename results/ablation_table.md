# Ablation grid (student)

Dataset: `oxford-iiit-pet`, seed 42. Signed deltas are relative to the FP32 teacher (score 0.4729).

| # | Config | Precision | Distill | Score | mIoU | Top-1 | F1 | ΔmIoU | ΔTop-1 | ΔF1 | Size (MB) |
|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | student_fp32_task | FP32 | task only | 0.4654 | 0.4431 | 0.1622 | 0.7908 | -0.0037 | -0.0060 | -0.0128 | 1.8177 |
| 2 | student_fp32_logit_kd | FP32 | logit KD | 0.4762 | 0.4406 | 0.1774 | 0.8105 | -0.0061 | +0.0093 | +0.0068 | 1.8177 |
| 3 | student_fp32_feature | FP32 | feature matching | 0.4713 | 0.4401 | 0.1701 | 0.8039 | -0.0066 | +0.0019 | +0.0002 | 1.8177 |
| 4 | student_fp32_dual | FP32 | dual | 0.4795 | 0.4416 | 0.1684 | 0.8285 | -0.0052 | +0.0003 | +0.0249 | 1.8177 |
| 5 | qat_int8_pertensor_task | QAT INT8 | task only | 0.4662 | 0.4366 | 0.1643 | 0.7975 | -0.0101 | -0.0038 | -0.0061 | 0.4733 |
| 6 | qat_int8_perchannel_task | QAT INT8 | task only | 0.4750 | 0.4467 | 0.1638 | 0.8145 | -0.0000 | -0.0044 | +0.0108 | 0.4733 |
| 7 | qat_int8_perchannel_dual | QAT INT8 | dual | 0.4721 | 0.4391 | 0.1687 | 0.8086 | -0.0076 | +0.0005 | +0.0050 | 0.4733 |
| 8 | qat_int4w_int8a_task | QAT INT4W/INT8A | task only | 0.4661 | 0.4373 | 0.1562 | 0.8048 | -0.0094 | -0.0120 | +0.0011 | 0.2798 |
| 9 | qat_int4w_int8a_dual | QAT INT4W/INT8A | dual | 0.4827 | 0.4398 | 0.1892 | 0.8191 | -0.0069 | +0.0210 | +0.0154 | 0.2798 |
