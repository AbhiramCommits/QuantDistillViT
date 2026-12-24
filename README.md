# QuantDistillViT

What do distillation, INT8, INT4 and QLoRA do to a small vision transformer? One model finds the pet in a photo, names its
breed and tells cats from dogs. A small student (0.48 M parameters) is compared with a teacher 5.7 times its size.

Trained and timed on an NVIDIA A40 with PyTorch 2.14. The tests also run without a GPU.

## Accuracy

[Oxford-IIIT Pet](https://www.robots.ox.ac.uk/~vgg/data/pets/): 3,312 training, 368 validation and 3,669 test photos (the
official test split). Everything was trained from scratch three times, with seeds 42, 43 and 44. The score is the mean of
segmentation mIoU, breed accuracy and cat-or-dog F1.

| | Score | mIoU | Breed | Cat or dog |
|---|---:|---:|---:|---:|
| Teacher | 0.471 ± 0.005 | 0.442 | 15.4% | 0.815 |
| Student | 0.469 ± 0.003 | 0.440 | 16.1% | 0.806 |
| Student with logit distillation | 0.479 ± 0.004 | 0.440 | 17.8% | 0.820 |

What each change does to the student, in points (score × 100), always compared within the same seed:

| Change | Average | Seed 42, 43, 44 |
|---|---:|---|
| Logit distillation | **+1.05** | +1.08, +1.37, +0.69 |
| Feature distillation | +0.18 | +0.60, +0.12, −0.18 |
| Both | +1.03 | +1.42, +0.98, +0.71 |
| INT8 after training | −0.04 | +0.08, −0.14, −0.06 |
| INT4 weights after training | −0.69 | −1.29, +0.14, −0.90 |
| INT4 weights and INT8 activations during training | +0.29 | +0.07, +0.06, +0.73 |
| QLoRA (rank 8) on the INT4 student, merged | **+0.71** | +0.58, +0.51, +1.02 |

Logit distillation and QLoRA help with every seed. INT8 costs nothing. The rest changes sign or is too small to tell
([all numbers](results/ablation_seeds.json)). INT4 in this table is simulated: rounded weights in ordinary FP32 math.

## Speed and size with real low-bit kernels

The seed-42 student on the A40 ([both models](results/gpu_latency.json)):

| | Score | One image, p50 | Images/s, batch 64 | File |
|---|---:|---:|---:|---:|
| PyTorch FP32 | 0.465 | 1.54 ms | 36,761 | 1.92 MB |
| TensorRT FP32 | 0.465 | 0.42 ms | 90,072 | 3.97 MB |
| **TensorRT FP16** | 0.465 | **0.33 ms** | **155,865** | 2.47 MB |
| TensorRT INT8 | 0.465 | 0.35 ms | 130,094 | 1.90 MB |
| torchao INT4 | 0.464 | 2.78 ms | 20,601 | 2.34 MB |
| bitsandbytes INT8 | 0.465 | 3.86 ms | 15,637 | 0.55 MB |
| bitsandbytes NF4 | 0.466 | 3.86 ms | 16,375 | **0.36 MB** |

On the CPU (Xeon 6342, 7 threads), ONNX Runtime FP32 is fastest at 0.64 ms. Real INT4 takes 0.84 ms and INT8 1.20 ms, in
files of 0.43 and 0.62 MB instead of 1.85 ([table](results/latency_table.md)).

So for this model, fewer bits save space but not time. The gain in speed comes from the compiler and FP16.

## Run it

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pytest -q
python scripts/run_all.py --smoke     # one epoch on a few images
python scripts/run_all.py             # everything for one seed, downloads the dataset
scripts/run_seeds.sh                  # three seeds and the tables above
```

For the GPU table, `pip install torchao==0.18.0 bitsandbytes==0.51.0 "tensorrt==10.13.3.9" onnx-ir`, then
`python scripts/run_gpu.py`. [results/README.md](results/README.md) lists the result files.

## Limitations

- The model is weak. It sees 64×64 pixels, starts without pretrained weights and names the right breed 16% of the time.
  The results compare compression methods, nothing more.
- The teacher is barely better than the student. A stronger teacher could change the distillation results.
- The QLoRA runs also train for 10 more epochs with distillation, so their gain is not from the adapters alone.
- Three seeds show which effects repeat. They are too few for exact sizes.
- Timings cover one GPU, one CPU and one small model. Low-bit kernels can pay off on larger ones.
- Merging a QLoRA adapter rounds the weights again. That cost 0.2 to 1.2 points at rank 8.

## What I learned

- One seed can tell any story. My formula for "how much of the INT4 loss distillation recovers" gave 245%, 0% and 0%, so I
  compare the same seed with and without a change instead.
- Simulated INT4 says nothing about speed. With real kernels, INT4 was slower than plain PyTorch.
- A smaller data type doesn't always mean a smaller file: torchao's INT4 file is larger than the FP32 one, because its
  packed format pads small layers.
