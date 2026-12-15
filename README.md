# jepa-lab

Controlled experiments on self-supervised joint-embedding (JEA / JEPA) learning, CIFAR-10 first.
Research notes, protocol and literature status: [RESEARCH.md](RESEARCH.md).

## Setup

Requires an NVIDIA GPU and [uv](https://docs.astral.sh/uv/). Python 3.12, PyTorch from the cu128 index
(pinned in `uv.lock`).

```bash
uv sync
uv run pytest -q          # loss equivalence with eb_jepa (if ~/jepa-refs/eb_jepa exists) + diagnostics sanity
```

CIFAR-10 is downloaded to `data/` on first run (torchvision checks the official MD5).

## Run

```bash
# 5-epoch smoke test
uv run python -m jepa_lab.train configs/jea_vicreg_resnet18.yaml exp_id=SMOKE-001_jea_vicreg_r18_5ep epochs=5 warmup_epochs=2 eval_every=1
# full reproduction of the eb_jepa CIFAR-10 VICReg config (300 epochs)
uv run python -m jepa_lab.train configs/jea_vicreg_resnet18.yaml exp_id=EXP-001_jea_vicreg_r18 seed=1
```

Any config key can be overridden as `key=value`.

## Layout

```
configs/        experiment configs (YAML)
src/jepa_lab/   data.py  models.py  losses.py  metrics.py  train.py  plots.py
experiments/    one card per experiment: question, hypothesis, budget, results, interpretation
results/        <exp_id>/seed<seed>/  config.yaml metrics.jsonl summary.json spectra.pt figures/  (committed)
checkpoints/    model weights (git-ignored)
reports/        written reports built from results/
tests/
```

Sub-packages (`encoders/`, `predictors/`, ...) will be split out when a second implementation exists.
