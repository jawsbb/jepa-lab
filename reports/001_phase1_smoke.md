# Report 001 — Phase 1 setup and first smoke test (2026-12-15)

All numbers below were measured in this repo (commit c0efd4d, run `SMOKE-001`), except those tagged [claim].

## 1. Environment (inspected)

| | |
|---|---|
| OS | Windows 10 Pro 19045 |
| CPU / RAM | Intel i5-14600KF (14 cores / 20 threads), 34 GB |
| GPU | **RTX 4060 Ti 8 GB** (sm_89, bf16). The RTX 4070 Super is not in this machine. |
| Driver | 621.24 (CUDA 13.5 capable) |
| Python / env | 3.12.11 via uv 0.6.3, `uv.lock` committed |
| PyTorch | 2.11.0+cu128, torchvision 0.26.0, cuDNN 9.19 |
| Data | CIFAR-10 official archive, MD5 `c58f30108f718f92721af3b95e74349a` (matches torchvision) |

Notes: the official CIFAR host throttles to ~50 KB/s per connection and caps at 8 parallel connections;
the archive was fetched with 8 parallel range requests and MD5-checked. No Triton on Windows →
no `torch.compile`; FLOP counting covers the cuDNN/aten ops only (all ops here).

## 2. Reference implementation (eb_jepa @ 966e61e, `examples/image_jepa`)

- **It is a JEA, not a JEPA**: two augmented views, shared ResNet-18 + 3-layer MLP projector
  (512 → 2048 → 2048 → 2048), VICReg (inv 1, std 1, cov 80) or SIGReg (λ = 10) on projector outputs.
- LARS (eta 0.02, clipped, biases/BN excluded), lr 0.3, wd 1e-4, batch 256, 300 epochs, warmup 10, bf16.
- Evaluation: an online linear probe on detached features, evaluated every epoch **on the test set**.
- [claim] ~90.1 % (VICReg) / ~91.0 % (SIGReg) best accuracy after 300 epochs.

Issues found in the reference and how we handle them (details: RESEARCH.md §4):
test set used as validation → we use a 45k/5k train/val split and touch test once;
scheduler off-by-one (epoch 0 runs at peak lr) → fixed; loss under bf16 → fp32.

## 3. What we built

`src/jepa_lab/` (≈ 500 lines): `data.py` (split, augmentations), `models.py` (ResNet-18 CIFAR + projector),
`losses.py` (VICReg, SIGReg — verified numerically identical to eb_jepa by `tests/test_losses.py`),
`metrics.py` (collapse diagnostics, kNN, linear probe), `train.py` (loop, logging, compute accounting),
`plots.py`.

Tensor path, one training step (B = 256):
`x₁, x₂ [B,3,32,32]` → encoder → `h [B,512]` → projector → `z [B,2048]` → `VICReg(z₁, z₂)` → scalar.
Gradients flow from the scalar through both branches into the shared weights; nothing is stopped.

## 4. Smoke test results (5 epochs, warmup 2, seed 42)

![training](../results/SMOKE-001_jea_vicreg_r18_5ep/seed42/figures/training.png)
![spectrum](../results/SMOKE-001_jea_vicreg_r18_5ep/seed42/figures/spectrum.png)

| | random init | epoch 5 |
|---|---|---|
| kNN val / test (%) | 32.5 / 34.5 | 35.1 / 37.8 |
| linear probe val / test (%) | 34.9 / 36.8 | 43.0 / 43.8 |
| train SSL loss | – | 1.553 (inv 0.125, var 1.328, cov 0.001) |
| val SSL loss | 1.794 | 1.572 |
| RankMe h / z | 398.6 / 1231 | 56.3 / 103 |
| mean pairwise cosine h / z | 0.92 / 0.33 | 0.71 / 0.61 |

| Compute | |
|---|---|
| params | 11.17 M encoder + 9.45 M projector |
| peak GPU memory | 5.36 GB |
| throughput | 1.59–1.75 k img/s (2 views each), 25.6–28.2 s/epoch |
| FLOPs | 2.20 TFLOP/step → 1.93 PFLOP for 5 epochs (~14 TFLOP/s achieved) |
| wall time | 211 s training + ~9 s per diagnostic pass |

## 5. Interpretation

1. **The pipeline works** and SSL features beat the random-init control after 5 epochs (+8 pt linear val).
2. **Training loss is a poor progress signal here**: it is dominated by the variance hinge
   (1.33 of 1.55), i.e. z std ≈ 0.38 ≪ 1. The invariance term is small because embeddings are still
   compressed — which is exactly how a near-collapsed solution looks.
3. **Transient dimensional collapse at the lr jump.** When lr goes from 3e-5 to 0.3, RankMe(h) drops
   398 → 33 and the singular spectrum concentrates (top-10 SVs: 29 % → 71 % of mass), while only
   4/512 dims die. The model recovers slowly (56 at epoch 5). Whether the 10-epoch warmup of the real
   config avoids this is an open question that EXP-001 answers for free.
4. **Our own mistake, caught**: the first random-init control used default BN running stats
   (mean 0, var 1) and showed SSL *worse* than random (40 % vs 43 %). Recalibrating BN on train
   images reversed the conclusion. Lesson: every control needs the same care as the method.

## 6. Limitations

- One seed, 5 epochs, shortened warmup: no claim about VICReg quality.
- Non-determinism: three identical runs gave 40.6 / 40.1 / 43.8 % linear test (cuDNN autotuning,
  amplified by the lr jump). Comparisons need ≥ 3 seeds and mean ± std.
- Our linear probe uses no augmentation and a different split than eb_jepa's online probe:
  expect lower numbers than the reported ~90 % even at 300 epochs.

## 7. Proposed next step — EXP-001 (needs approval)

Full reproduction of the eb_jepa VICReg config, 300 epochs, seeds {1, 2, 3}.

| | per seed | 3 seeds |
|---|---|---|
| wall time (4060 Ti) | ≈ 2.3 h (300 × 26.8 s + 30 diagnostics × 9 s) | ≈ 7 h, sequential |
| compute | ≈ 116 PFLOP | ≈ 347 PFLOP |
| energy (≈ 160 W board power) | ≈ 0.4 kWh | ≈ 1.1 kWh |
| disk | ~165 MB checkpoint (weights + LARS momentum) | ~0.5 GB |

Questions it answers: does our protocol reach the [claim] ~90 % regime (adjusted for the probe
difference)? Does the 10-epoch warmup avoid the transient collapse? How large is seed variance?
Cheaper alternative first: 1 seed × 100 epochs (≈ 45 min) to check the trend before committing 7 h.
