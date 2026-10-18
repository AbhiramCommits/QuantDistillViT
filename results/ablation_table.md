# Ablation grid (student)

Dataset: `synthetic-road-scene`, seed 42. Signed deltas are relative to the FP32 teacher (score 0.6434).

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
