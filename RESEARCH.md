# Research notes

Status tags: **[verified]** = checked against the paper/code in this repo's history;
**[claim]** = reported by authors, not reproduced by us; **[hypothesis]** = ours, untested.

## 1. Literature (Phase 1 scope)

| Work | Reference | Code | Status |
|---|---|---|---|
| A Path Towards Autonomous Machine Intelligence (LeCun, 2022) | openreview.net/pdf?id=BZ5a1r-kVsf | – | cited by eb_jepa README |
| VICReg (Bardes, Ponce, LeCun, 2022) | arXiv:2105.04906 | github.com/facebookresearch/vicreg | cloned |
| I-JEPA (Assran et al., 2023) | arXiv:2301.08243 | github.com/facebookresearch/ijepa | cloned, not yet read |
| V-JEPA (Bardes et al., 2024) | arXiv:2404.08471 | github.com/facebookresearch/jepa | not yet read |
| LeJEPA / SIGReg (Balestriero, LeCun, 2025) | arXiv:2511.08544 | github.com/rbalestr-lab/lejepa | existence verified |
| EB-JEPA (Terver et al., 2026) | arXiv:2602.03604 | github.com/facebookresearch/eb_jepa @ 966e61e | code read for image example |
| LeWorldModel (Maes et al., 2026) | arXiv:2603.19312 | github.com/lucas-maes/le-wm | existence verified |
| SADL (Sun et al., 2026) | arXiv:2611.21596 | github.com/zju3dv/SADL | existence verified |
| RankMe (Garrido et al., 2023) | arXiv:2210.02885 | – | used for effective rank |

Not to confuse with SADL: λ-JEPA / SACReg (arXiv:2609.35288), a different spectral anti-collapse regularizer.

[claim] eb_jepa image example, CIFAR-10, ResNet-18, 300 epochs, *online* linear probe evaluated on
the official test set: VICReg ≈ 90.1 %, SIGReg ≈ 91.0 % best; ≈ 87–88 % without projector.

## 2. JEA vs JEPA — what the CIFAR-10 baseline actually is

**JEA (joint-embedding architecture).** Two views x₁, x₂ of the same image go through the *same*
encoder f and projector g: zᵢ = g(f(xᵢ)). The energy is the distance between embeddings,
E(x₁, x₂) = ‖z₁ − z₂‖². Training makes E low for views of the same image. Nothing is *predicted*:
the representation is simply asked to be **invariant** to the augmentations.

**JEPA (joint-embedding *predictive* architecture).** A context encoder sees x (e.g. visible patches),
a target encoder sees y (e.g. masked patches), and a **predictor** p, conditioned on *where/what* to
predict (mask tokens, positions, actions, time), maps the context embedding to the target embedding:
E(x, y) = ‖p(f_ctx(x), cond) − sg(f_tgt(y))‖². The representation must contain information that
lets the predictor infer the target, rather than only be invariant.

The eb_jepa image example is explicitly a **JEA** ("methods studied here are JEAs as there is no
predictor", examples/image_jepa/README.md). Our Phase-1 baseline is therefore a JEA. Step 3 adds a
predictor, masking and a target encoder to turn it into a JEPA.

## 3. Why collapse happens, and what each term does

With only the invariance term, the global minimum is trivial: f(x) = c for all x gives E = 0.
Gradient descent finds it easily because nothing penalizes it — **complete collapse**. A subtler
failure is **dimensional collapse**: embeddings vary, but only along a few directions
(low effective rank), so most of the capacity is unused.

VICReg (implementation in `src/jepa_lab/losses.py`), on z ∈ ℝ^{B×D}:

- invariance  `mse(z₁, z₂)`: pulls the two views together (the only "learning signal").
- variance    `mean_d relu(1 − std_d(z))`, per view: each dimension must keep std ≥ 1 across the batch.
  Kills complete collapse. Gradient is zero once std ≥ 1 (hinge), so it does not inflate scale.
- covariance  `mean_{i≠j} Cov(z)_{ij}²`, per view: decorrelates dimensions, fights dimensional collapse.

Scaling note [verified by reading both codebases]: original VICReg uses weights (25, 25, 1) with the
covariance term **summed** over off-diagonals / D. eb_jepa averages over the D(D−1) off-diagonals
and uses (1, 1, 80). With D = 2048: 80 / 2047 ≈ 0.039 ≈ 1/25, so both parameterizations give
nearly the same relative weights.

SIGReg / BCS: project z on M = 256 random unit directions; for each 1-D projection, the
Epps–Pulley statistic measures the distance between its empirical characteristic function and that
of N(0,1). Minimizing it pushes every 1-D marginal — hence (in the limit, by Cramér–Wold) the full
distribution — towards an isotropic Gaussian, which excludes both collapse modes. One weight λ.

Where the gradient flows (JEA): the loss is on z; gradients go through the projector into the
encoder, through **both** branches (no stop-gradient, shared weights). BatchNorm statistics are
computed per view (two separate forward passes). Downstream evaluation uses h = f(x) (512-d),
discarding the projector.

## 4. Experimental protocol (Phase 1)

- Split: official train 50k → 45k `train` + 5k `val` (fixed `split_seed=0`). Test 10k: final report only.
- Pretraining is label-free (labels dropped in `TwoViews`).
- Diagnostics every `eval_every` epochs, on val features, label-free: SSL val loss (fixed augmentation seed,
  eval-mode BN), per-dim std, |off-diag correlation|, RankMe effective rank, singular spectrum,
  mean pairwise cosine — for both h (encoder) and z (projector).
- kNN (k=20, cosine, T=0.07) train→val during training: cheap selection signal (uses labels, never in the loss).
- Final: kNN train→val/test, and a linear probe (logistic regression on standardized frozen h,
  no augmentation, weight decay chosen on val, test reported once).
- Compute: params, peak GPU memory, wall time, throughput, FLOPs/step via torch FlopCounterMode.

### Deliberate deviations from eb_jepa (and why)

| eb_jepa | ours | why |
|---|---|---|
| online probe trained during SSL, evaluated each epoch on **test** | offline probe on frozen features, val for selection, test once | avoid test-set selection; keep labels out of the training loop |
| scheduler applied at epoch end → epoch 0 runs at peak lr 0.3, no warmup | applied at epoch start | follows the documented intent (warmup) |
| loss computed under bf16 autocast | loss in fp32 | covariance/characteristic-function terms are precision-sensitive |
| GradScaler with bf16 | none | unneeded with bf16 |
| eval with training BN running stats | BN stats recalibrated on clean train images before every measurement | at init running stats are defaults (0/1); applying it everywhere keeps init and final comparable |

Consequence: our linear-probe numbers are **not directly comparable** to eb_jepa's reported numbers
(no augmentation in our probe, different eval split). A 300-epoch run is needed before comparing at all.

## 5. Open hypotheses (not tested yet)

- [hypothesis] The quirk `conv1 padding=2` (34×34 maps) has negligible effect on accuracy. Kept for fidelity.
- [hypothesis] Effective rank of h at early epochs predicts final linear-probe accuracy across
  regularizer settings (RankMe's claim, [claim] in its paper) — testable for free from our logs.
