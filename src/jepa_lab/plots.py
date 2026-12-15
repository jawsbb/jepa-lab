"""Figures for one run directory. Also runnable: uv run python -m jepa_lab.plots results/<exp>/seed<s>"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch


def plot_run(run_dir):
    run_dir = Path(run_dir)
    rows = [json.loads(l) for l in (run_dir / "metrics.jsonl").read_text().splitlines()]
    out = run_dir / "figures"
    out.mkdir(exist_ok=True)

    def series(key):
        pts = [(r["epoch"], r[key]) for r in rows if key in r]
        return [p[0] for p in pts], [p[1] for p in pts]

    panels = [
        ("SSL loss", ["train_loss", "val_loss"]),
        ("loss terms (train)", [k for k in rows[-1] if k.startswith("train_") and k != "train_loss"]),
        ("kNN val acc (%)", ["knn_val"]),
        ("effective rank (RankMe)", ["h_eff_rank", "z_eff_rank"]),
        ("mean per-dim std", ["h_std_mean", "z_std_mean"]),
        ("mean pairwise cosine", ["h_cos_mean", "z_cos_mean"]),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(14, 7))
    for ax, (title, keys) in zip(axes.flat, panels):
        for k in keys:
            x, y = series(k)
            ax.plot(x, y, marker="o", ms=3, label=k)
        ax.set_title(title)
        ax.set_xlabel("epoch")
        ax.legend(fontsize=7)
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "training.png", dpi=120)
    plt.close(fig)

    spectra = torch.load(run_dir / "spectra.pt")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, name in zip(axes, ("h", "z")):
        for tag, s in spectra.items():
            s = s[name]
            ax.semilogy(range(1, len(s) + 1), (s / s.max()).numpy(), label=tag)
        ax.set_title(f"normalized singular values of val {name}")
        ax.set_xlabel("index")
        ax.legend()
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "spectrum.png", dpi=120)
    plt.close(fig)


if __name__ == "__main__":
    plot_run(sys.argv[1])
