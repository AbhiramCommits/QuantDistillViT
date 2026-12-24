# Ablation grid (student)

Dataset: `oxford-iiit-pet`, seed 43. Signed deltas are relative to the FP32 teacher (score 0.4648).

| # | Config | Precision | Distill | Score | mIoU | Top-1 | F1 | ΔmIoU | ΔTop-1 | ΔF1 | Size (MB) |
|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | student_fp32_task | FP32 | task only | 0.4697 | 0.4378 | 0.1491 | 0.8223 | +0.0055 | +0.0049 | +0.0044 | 1.8177 |
| 2 | student_fp32_logit_kd | FP32 | logit KD | 0.4834 | 0.4427 | 0.1791 | 0.8286 | +0.0103 | +0.0349 | +0.0107 | 1.8177 |
| 3 | student_fp32_feature | FP32 | feature matching | 0.4710 | 0.4349 | 0.1564 | 0.8216 | +0.0025 | +0.0123 | +0.0037 | 1.8177 |
| 4 | student_fp32_dual | FP32 | dual | 0.4796 | 0.4412 | 0.1769 | 0.8206 | +0.0088 | +0.0327 | +0.0027 | 1.8177 |
| 5 | qat_int8_pertensor_task | QAT INT8 | task only | 0.4686 | 0.4381 | 0.1575 | 0.8100 | +0.0057 | +0.0134 | -0.0079 | 0.4733 |
| 6 | qat_int8_perchannel_task | QAT INT8 | task only | 0.4689 | 0.4463 | 0.1526 | 0.8077 | +0.0139 | +0.0084 | -0.0102 | 0.4733 |
| 7 | qat_int8_perchannel_dual | QAT INT8 | dual | 0.4826 | 0.4407 | 0.1799 | 0.8272 | +0.0084 | +0.0357 | +0.0093 | 0.4733 |
| 8 | qat_int4w_int8a_task | QAT INT4W/INT8A | task only | 0.4704 | 0.4387 | 0.1494 | 0.8230 | +0.0064 | +0.0052 | +0.0051 | 0.2798 |
| 9 | qat_int4w_int8a_dual | QAT INT4W/INT8A | dual | 0.4774 | 0.4359 | 0.1709 | 0.8255 | +0.0035 | +0.0267 | +0.0076 | 0.2798 |
