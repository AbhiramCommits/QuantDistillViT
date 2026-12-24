# Ablation grid (student)

Dataset: `oxford-iiit-pet`, seed 44. Signed deltas are relative to the FP32 teacher (score 0.4742).

| # | Config | Precision | Distill | Score | mIoU | Top-1 | F1 | ΔmIoU | ΔTop-1 | ΔF1 | Size (MB) |
|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | student_fp32_task | FP32 | task only | 0.4717 | 0.4378 | 0.1717 | 0.8057 | -0.0096 | +0.0213 | -0.0190 | 1.8177 |
| 2 | student_fp32_logit_kd | FP32 | logit KD | 0.4787 | 0.4370 | 0.1785 | 0.8205 | -0.0104 | +0.0281 | -0.0042 | 1.8177 |
| 3 | student_fp32_feature | FP32 | feature matching | 0.4700 | 0.4372 | 0.1562 | 0.8165 | -0.0102 | +0.0057 | -0.0082 | 1.8177 |
| 4 | student_fp32_dual | FP32 | dual | 0.4788 | 0.4349 | 0.1747 | 0.8268 | -0.0125 | +0.0243 | +0.0021 | 1.8177 |
| 5 | qat_int8_pertensor_task | QAT INT8 | task only | 0.4707 | 0.4408 | 0.1673 | 0.8040 | -0.0066 | +0.0169 | -0.0207 | 0.4733 |
| 6 | qat_int8_perchannel_task | QAT INT8 | task only | 0.4665 | 0.4361 | 0.1534 | 0.8101 | -0.0113 | +0.0030 | -0.0146 | 0.4733 |
| 7 | qat_int8_perchannel_dual | QAT INT8 | dual | 0.4799 | 0.4396 | 0.1717 | 0.8283 | -0.0078 | +0.0213 | +0.0036 | 0.4733 |
| 8 | qat_int4w_int8a_task | QAT INT4W/INT8A | task only | 0.4791 | 0.4368 | 0.1747 | 0.8257 | -0.0106 | +0.0243 | +0.0010 | 0.2798 |
| 9 | qat_int4w_int8a_dual | QAT INT4W/INT8A | dual | 0.4777 | 0.4396 | 0.1660 | 0.8276 | -0.0078 | +0.0155 | +0.0029 | 0.2798 |
