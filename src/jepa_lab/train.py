"""SSL pretraining on CIFAR-10 with periodic label-free diagnostics and final frozen evaluation.

Usage:  uv run python -m jepa_lab.train configs/<config>.yaml [key=value ...]
Outputs: results/<exp_id>/seed<seed>/{config.yaml, metrics.jsonl, summary.json, spectra.pt, figures/}
"""

import copy
import json
import math
import platform
import random
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf
from torch.utils.data import DataLoader
from torch.utils.flop_counter import FlopCounterMode

from jepa_lab.data import eval_arrays, ssl_datasets
from jepa_lab.losses import build_loss
from jepa_lab.metrics import encode, knn_accuracy, linear_probe, recalibrate_bn, representation_stats
from jepa_lab.models import JEA
from jepa_lab.plots import plot_run

ROOT = Path(__file__).resolve().parents[2]


class LARS(torch.optim.Optimizer):
    """LARS exactly as in eb_jepa examples/image_jepa/main.py (eta=0.02, clip_lr, biases/norms excluded).

    For each weight tensor p, the step is scaled by the trust ratio eta*||p|| / (||g|| + wd*||p||),
    clipped so the effective lr never exceeds the global lr. 1-D params (biases, BN) get plain SGD
    with no weight decay.
    """

    def __init__(self, params, lr, weight_decay=0.0, momentum=0.9, eta=0.02, eps=1e-8):
        super().__init__(params, dict(lr=lr, weight_decay=weight_decay, momentum=momentum, eta=eta, eps=eps))

    @torch.no_grad()
    def step(self, closure=None):
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                d_p = p.grad
                if p.ndim != 1:
                    p_norm, g_norm = torch.norm(p), torch.norm(p.grad)
                    if p_norm != 0 and g_norm != 0:
                        trust = group["eta"] * p_norm / (g_norm + p_norm * group["weight_decay"] + group["eps"])
                        trust = torch.clamp(trust / group["lr"], max=1.0)  # clip_lr
                        d_p = d_p.add(p, alpha=group["weight_decay"]) * trust
                state = self.state[p]
                if "momentum_buffer" not in state:
                    state["momentum_buffer"] = d_p.clone()
                else:
                    state["momentum_buffer"].mul_(group["momentum"]).add_(d_p)
                p.add_(state["momentum_buffer"], alpha=-group["lr"])


def lr_at(epoch, cfg):
    """Per-epoch warmup + cosine, same formula as eb_jepa WarmupCosineScheduler, but applied at the
    *start* of each epoch (eb_jepa applies it at the end, so its epoch 0 runs at the peak lr)."""
    if epoch < cfg.warmup_epochs:
        return cfg.warmup_start_lr + epoch * (cfg.lr - cfg.warmup_start_lr) / max(cfg.warmup_epochs - 1, 1)
    progress = (epoch - cfg.warmup_epochs) / (cfg.epochs - cfg.warmup_epochs)
    return cfg.min_lr + 0.5 * (cfg.lr - cfg.min_lr) * (1 + math.cos(math.pi * progress))


def git_state():
    run = lambda *a: subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    return {"commit": run("rev-parse", "HEAD"), "dirty": bool(run("status", "--porcelain", "--", ".", ":!results"))}


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = True  # faster; makes runs not bitwise deterministic


@torch.no_grad()
def val_ssl_loss(model, loss_fn, val_ds, batch_size, eval_seed=0):
    """SSL loss on the held-out val split with the *same* augmentations at every evaluation
    (fixed seed, isolated RNG), model in eval mode. Label-free."""
    model.eval()
    totals, n = {}, 0
    with torch.random.fork_rng():
        torch.manual_seed(eval_seed)
        for v1, v2 in DataLoader(val_ds, batch_size=batch_size, drop_last=True):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                _, z1 = model(v1.cuda())
                _, z2 = model(v2.cuda())
            for k, v in loss_fn(z1.float(), z2.float()).items():
                totals[k] = totals.get(k, 0.0) + v.item()
            n += 1
    model.train()
    return {k: v / n for k, v in totals.items()}


def diagnostics(model, loss_fn, val_ds, arrays, cfg):
    """Label-free collapse diagnostics on val features + kNN(train->val) as a cheap selection signal."""
    h_tr, _ = encode(model, arrays["train"][0])
    h_va, z_va = encode(model, arrays["val"][0])
    out = {f"val_{k}": v for k, v in val_ssl_loss(model, loss_fn, val_ds, cfg.batch_size).items()}
    spectra = {}
    for name, f in (("h", h_va), ("z", z_va)):
        stats, s = representation_stats(f)
        out.update({f"{name}_{k}": v for k, v in stats.items()})
        spectra[name] = s
    out["knn_val"] = knn_accuracy(h_tr, arrays["train"][1], h_va, arrays["val"][1])
    return out, spectra


def frozen_eval(model, arrays, seed):
    """kNN and linear probe on frozen encoder features h (the projector is discarded, as in eb_jepa)."""
    feats, labels = {}, {}
    for split, (x, y) in arrays.items():
        feats[split], _ = encode(model, x)
        labels[split] = y
    return {
        "knn_val": knn_accuracy(feats["train"], labels["train"], feats["val"], labels["val"]),
        "knn_test": knn_accuracy(feats["train"], labels["train"], feats["test"], labels["test"]),
        "linear": linear_probe(feats, labels, seed=seed),
    }


def count_flops_per_step(model, loss_fn, batch):
    """FLOPs of one forward+backward on both views (counted on a copy; optimizer step excluded)."""
    m = copy.deepcopy(model)
    v1, v2 = batch
    with FlopCounterMode(display=False) as fc:
        _, z1 = m(v1)
        _, z2 = m(v2)
        loss_fn(z1.float(), z2.float())["loss"].backward()
    return fc.get_total_flops()


def main(argv):
    cfg = OmegaConf.merge(OmegaConf.load(argv[0]), OmegaConf.from_dotlist(argv[1:]))
    run_dir = ROOT / "results" / cfg.exp_id / f"seed{cfg.seed}"
    ckpt_dir = ROOT / "checkpoints" / cfg.exp_id / f"seed{cfg.seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    OmegaConf.save(cfg, run_dir / "config.yaml")
    seed_everything(cfg.seed)

    train_ds, val_ds = ssl_datasets(cfg.val_size, cfg.split_seed)
    arrays = eval_arrays(cfg.val_size, cfg.split_seed)
    loader = DataLoader(
        train_ds, batch_size=cfg.batch_size, shuffle=True, drop_last=True,
        num_workers=cfg.num_workers, pin_memory=True, persistent_workers=True,
        generator=torch.Generator().manual_seed(cfg.seed),
    )

    model = JEA(cfg.proj_hidden_dim, cfg.proj_output_dim).cuda()
    loss_fn = build_loss(cfg)
    opt = LARS(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    n_params = {
        "encoder": sum(p.numel() for p in model.encoder.parameters()),
        "projector": sum(p.numel() for p in model.projector.parameters()),
    }

    log = open(run_dir / "metrics.jsonl", "w")

    def write(row):
        log.write(json.dumps(row) + "\n")
        log.flush()
        print({k: round(v, 4) if isinstance(v, float) else v for k, v in row.items()}, flush=True)

    recalibrate_bn(model, arrays["train"][0])  # init running stats are defaults; see metrics.recalibrate_bn
    diag, spectra0 = diagnostics(model, loss_fn, val_ds, arrays, cfg)
    write({"epoch": 0, **diag})  # epoch 0 = random init, before any update
    spectra = {"init": spectra0}
    init_eval = frozen_eval(model, arrays, cfg.seed)  # random-init control: SSL must beat this

    flops_per_step = None
    torch.cuda.reset_peak_memory_stats()
    t_start = time.perf_counter()
    for epoch in range(cfg.epochs):
        lr = lr_at(epoch, cfg)
        for g in opt.param_groups:
            g["lr"] = lr
        sums, steps = {}, 0
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for v1, v2 in loader:
            v1, v2 = v1.cuda(non_blocking=True), v2.cuda(non_blocking=True)
            if flops_per_step is None:
                flops_per_step = count_flops_per_step(model, loss_fn, (v1, v2))
            with torch.autocast("cuda", dtype=torch.bfloat16):
                _, z1 = model(v1)  # [B, Dz]
                _, z2 = model(v2)
            losses = loss_fn(z1.float(), z2.float())  # loss in fp32 (eb_jepa computes it under bf16 autocast)
            opt.zero_grad(set_to_none=True)
            losses["loss"].backward()
            opt.step()
            for k, v in losses.items():
                sums[k] = sums.get(k, 0.0) + v.detach()
            steps += 1
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        row = {"epoch": epoch + 1, "lr": lr, "epoch_time_s": dt,
               "throughput_img_s": steps * cfg.batch_size / dt,
               **{f"train_{k}": (v / steps).item() for k, v in sums.items()}}
        if (epoch + 1) % cfg.eval_every == 0 or epoch + 1 == cfg.epochs:
            diag, last_spectra = diagnostics(model, loss_fn, val_ds, arrays, cfg)
            row.update(diag)
        write(row)
    train_time = time.perf_counter() - t_start
    spectra["final"] = last_spectra
    peak_mem = torch.cuda.max_memory_allocated()
    torch.save({"model": model.state_dict(), "optimizer": opt.state_dict(), "cfg": OmegaConf.to_container(cfg)},
               ckpt_dir / "last.pt")

    final = frozen_eval(model, arrays, cfg.seed)
    torch.save(spectra, run_dir / "spectra.pt")
    steps_total = steps * cfg.epochs
    summary = {
        "exp_id": cfg.exp_id, "seed": cfg.seed, "git": git_state(),
        "env": {"python": platform.python_version(), "torch": torch.__version__, "cuda": torch.version.cuda,
                "gpu": torch.cuda.get_device_name(0), "os": platform.platform()},
        "params": n_params,
        "compute": {"train_time_s": train_time, "peak_gpu_mem_gb": peak_mem / 1e9,
                    "mean_throughput_img_s": steps_total * cfg.batch_size / train_time,
                    "flops_per_step": flops_per_step, "total_train_pflops": flops_per_step * steps_total / 1e15,
                    "gpu_hours": train_time / 3600},
        "final_diagnostics": diag,
        "init_eval": init_eval,
        "final_eval": final,
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    plot_run(run_dir)
    print(json.dumps(final, indent=2))


if __name__ == "__main__":
    main(sys.argv[1:])
