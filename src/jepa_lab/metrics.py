"""Representation diagnostics and label-based downstream evaluation (frozen features).

Labels appear only in this module, and only after/alongside pretraining, never in the SSL loss.
"""

import torch
import torch.nn.functional as F


@torch.no_grad()
def encode(model, x, batch_size=1000, device="cuda"):
    """x [N,3,32,32] (CPU) -> h [N,512], z [N,Dz] (GPU float32), model in eval mode (BN running stats)."""
    was_training = model.training
    model.eval()
    hs, zs = [], []
    for xb in x.split(batch_size):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            h, z = model(xb.to(device, non_blocking=True))
        hs.append(h.float())
        zs.append(z.float())
    model.train(was_training)
    return torch.cat(hs), torch.cat(zs)


@torch.no_grad()
def recalibrate_bn(model, x, batch_size=1000, device="cuda"):
    """Set every BatchNorm's running stats to the exact average of batch stats over x.

    Applied before every measurement (init, periodic, final) so all are measured the same way.
    Essential at init, where running stats are still the defaults (mean 0, var 1). Does not change
    any weight, and train-mode forwards ignore running stats, so the training trajectory is unaffected.
    """
    bns = [m for m in model.modules() if isinstance(m, torch.nn.modules.batchnorm._BatchNorm)]
    momenta, was_training = [m.momentum for m in bns], model.training
    for m in bns:
        m.reset_running_stats()
        m.momentum = None  # cumulative average
    model.train()
    for xb in x.split(batch_size):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            model(xb.to(device, non_blocking=True))
    for m, mom in zip(bns, momenta):
        m.momentum = mom
    model.train(was_training)


@torch.no_grad()
def representation_stats(x):
    """Collapse diagnostics for features x [N, D]. Returns (scalar dict, singular values [min(N,D)]).

    - std_mean / std_min: per-dimension std. Complete collapse -> all ~0.
    - corr_offdiag_abs: mean |off-diagonal correlation|. Dimensional collapse -> dims become redundant.
    - eff_rank: RankMe (Garrido et al., 2023) = exp(entropy of normalized singular values),
      in [1, min(N,D)]. Counts how many directions are actually used.
    - cos_mean: mean pairwise cosine similarity (uncentered). Near 1 -> all embeddings point the same way.
    """
    n, d = x.shape
    xc = x - x.mean(0)
    std = xc.std(0)
    corr = (xc.T @ xc / (n - 1)) / (std[:, None] * std[None, :] + 1e-8)
    off = ~torch.eye(d, dtype=torch.bool, device=x.device)
    s = torch.linalg.svdvals(xc)
    p = s / s.sum()
    eff_rank = torch.exp(-(p * torch.log(p + 1e-12)).sum())
    xn = F.normalize(x, dim=1)
    cos_mean = ((xn.sum(0) ** 2).sum() - n) / (n * (n - 1))  # mean of off-diagonal xn @ xn.T
    stats = {
        "std_mean": std.mean(), "std_min": std.min(),
        "corr_offdiag_abs": corr[off].abs().mean(),
        "eff_rank": eff_rank, "cos_mean": cos_mean,
    }
    return {k: v.item() for k, v in stats.items()}, s.cpu()


@torch.no_grad()
def knn_accuracy(train_f, train_y, test_f, test_y, k=20, temperature=0.07, num_classes=10):
    """Weighted cosine kNN (Wu et al., 2018): each of the k neighbours votes exp(sim / T)."""
    train_f, test_f = F.normalize(train_f, dim=1), F.normalize(test_f, dim=1)
    train_y, test_y = train_y.to(train_f.device), test_y.to(train_f.device)
    correct = 0
    for f, y in zip(test_f.split(1000), test_y.split(1000)):
        sim, idx = (f @ train_f.T).topk(k, dim=1)  # [b, k]
        votes = torch.zeros(len(f), num_classes, device=f.device)
        votes.scatter_add_(1, train_y[idx], (sim / temperature).exp())
        correct += (votes.argmax(1) == y).sum().item()
    return 100.0 * correct / len(test_y)


def linear_probe(feats, labels, weight_decays=(0.0, 1e-5, 1e-4, 1e-3), epochs=100,
                 batch_size=1024, lr=1e-3, seed=0, num_classes=10):
    """Logistic regression on frozen, standardized features (no augmentation).

    feats/labels: {"train","val","test"} -> tensors. Weight decay chosen on val; test reported
    for that single choice. Returns dict(val_acc, test_acc, weight_decay).
    """
    dev = feats["train"].device
    mu, sd = feats["train"].mean(0), feats["train"].std(0) + 1e-6
    f = {k: (v - mu) / sd for k, v in feats.items()}
    y = {k: v.to(dev) for k, v in labels.items()}
    n = len(f["train"])
    best = None
    for wd in weight_decays:
        g = torch.Generator(device=dev).manual_seed(seed)
        clf = torch.nn.Linear(f["train"].size(1), num_classes).to(dev)
        opt = torch.optim.AdamW(clf.parameters(), lr=lr, weight_decay=wd)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
        for _ in range(epochs):
            for idx in torch.randperm(n, device=dev, generator=g).split(batch_size):
                loss = F.cross_entropy(clf(f["train"][idx]), y["train"][idx])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
            sched.step()
        with torch.no_grad():
            acc = {k: 100.0 * (clf(f[k]).argmax(1) == y[k]).float().mean().item() for k in ("val", "test")}
        if best is None or acc["val"] > best["val_acc"]:
            best = {"val_acc": acc["val"], "test_acc": acc["test"], "weight_decay": wd}
    return best
