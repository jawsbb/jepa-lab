"""SSL objectives, numerically identical to eb_jepa/losses.py (see tests/test_losses.py).

All take two embedding batches z1, z2: [B, D] and return a dict with a scalar "loss".
"""

import torch
import torch.nn.functional as F


def std_hinge(z, margin=1.0):
    """Variance term: mean_d relu(margin - std_d). Pushes every dimension to std >= margin."""
    z = z - z.mean(0)
    return F.relu(margin - torch.sqrt(z.var(0) + 1e-4)).mean()


def cov_offdiag(z):
    """Covariance term: mean of squared off-diagonal covariance entries (D*(D-1) entries)."""
    b, d = z.shape
    z = z - z.mean(0)
    cov = z.T @ z / (b - 1)  # [D, D]
    off = cov.flatten()[:-1].view(d - 1, d + 1)[:, 1:].flatten()
    return off.pow(2).mean()


def vicreg(z1, z2, std_coeff=1.0, cov_coeff=80.0):
    inv = F.mse_loss(z1, z2)
    var = std_hinge(z1) + std_hinge(z2)
    cov = cov_offdiag(z1) + cov_offdiag(z2)
    return {"loss": inv + std_coeff * var + cov_coeff * cov, "inv": inv, "var": var, "cov": cov}


def epps_pulley(x, t_min=-3.0, t_max=3.0, n_points=10):
    """Per-column Epps-Pulley statistic: weighted L2 distance between the empirical
    characteristic function of x [N, M] and that of N(0,1). Returns [M]."""
    t = torch.linspace(t_min, t_max, n_points, device=x.device)
    phi = torch.exp(-0.5 * t**2)
    ecf = torch.exp(1j * x.unsqueeze(2) * t).mean(0)  # [M, T] complex
    return torch.trapz(phi * (ecf - phi).abs() ** 2, t, dim=1)


class SIGReg:
    """eb_jepa `BCS`: invariance + lmbd * Epps-Pulley on random 1-D projections (slices).

    Stateful: the slice directions are re-drawn each call from seed = step counter.
    """

    def __init__(self, lmbd=10.0, num_slices=256):
        self.lmbd, self.num_slices, self.step = lmbd, num_slices, 0

    def __call__(self, z1, z2):
        with torch.no_grad():
            g = torch.Generator(device=z1.device).manual_seed(self.step)
            A = torch.randn(z1.size(1), self.num_slices, device=z1.device, generator=g)
            A /= A.norm(p=2, dim=0)
        self.step += 1
        sig = (epps_pulley(z1 @ A).mean() + epps_pulley(z2 @ A).mean()) / 2
        inv = F.mse_loss(z1, z2)
        return {"loss": inv + self.lmbd * sig, "inv": inv, "sigreg": sig}


def build_loss(cfg):
    if cfg.loss == "vicreg":
        return lambda z1, z2: vicreg(z1, z2, cfg.std_coeff, cfg.cov_coeff)
    if cfg.loss == "sigreg":
        return SIGReg(cfg.sigreg_lambda)
    raise ValueError(f"unknown loss {cfg.loss!r}")
