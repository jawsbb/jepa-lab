# SMOKE-001 — JEA VICReg ResNet-18, 5-epoch smoke test

| Field | Value |
|---|---|
| ID | SMOKE-001_jea_vicreg_r18_5ep (+ SANITY_sigreg_1ep, pipeline check only) |
| Date | 2026-12-15 |
| Question | Does the reproduced eb_jepa CIFAR-10 JEA pipeline train end-to-end on the local GPU, and are all metrics produced? |
| Hypothesis | Training runs without error within 8 GB; SSL loss decreases; after 5 epochs frozen features beat a random-init encoder on kNN and linear probe. |
| Config | `configs/jea_vicreg_resnet18.yaml` + `epochs=5 warmup_epochs=2 eval_every=1` (resolved copy in the results dir) |
| Seed | 42 (split_seed 0) |
| Git commit | 426202e (clean) |
| Budget (planned / used) | ~5 min / 3.4 min, 1.93 PFLOP, RTX 4060 Ti 8 GB |
| Results | `results/SMOKE-001_jea_vicreg_r18_5ep/seed42/`, narrative in `reports/001_phase1_smoke.md` |

## Results (single run — not a measurement of method quality)

| | random init | after 5 epochs |
|---|---|---|
| kNN val / test (%) | 32.5 / 34.0 | 35.8 / 36.3 |
| linear probe val / test (%) | 35.0 / 36.7 | 40.4 / 41.6 |
| val SSL loss | 1.803 | 1.581 |
| RankMe h (of 512) / z (of 2048) | 398.6 / 1231 | 34.8 / 84.5 |

Compute: 20.6 M params (11.17 M encoder + 9.45 M projector), 1.95 GB peak allocated GPU memory,
1.72–1.80 k img/s steady (24.9–26.0 s/epoch), 2.20 TFLOP/step.
All measurements use BN running stats recalibrated on clean train images (see RESEARCH.md §4).

## Interpretation

- Hypothesis supported: the pipeline works and SSL features beat the random-init control (+5 pt linear val).
- The first epoch at peak lr (warmup jumps 3e-5 → 0.3) produces a sharp **dimensional collapse** of h
  (RankMe 412 → 21), with partial recovery (35 at epoch 5). Diagnosis on an earlier identical run:
  only 4/512 dims die; the spectrum concentrates (top-10 singular values: 29 % → 71 % of mass).
- The variance hinge is far from satisfied (z std ≈ 0.33 ≪ 1): VICReg is still in its early phase.

## Limitations

- 5 epochs, 2-epoch warmup: says nothing about the 300-epoch method.
- Same config and seed, four runs during development: linear test 40.6 / 40.1 / 43.8 / 41.6 %
  (code evolved between runs only in the evaluation path, never in training). cuDNN non-determinism
  (`cudnn.benchmark`) amplified by the lr jump → ~3 pt spread. Multi-seed is mandatory.
- Our first random-init control evaluated with default BN running stats and wrongly showed SSL < random.

## Next experiment

EXP-001: full 300-epoch reproduction (10-epoch warmup) × 3 seeds — budget in the report, awaiting approval.
