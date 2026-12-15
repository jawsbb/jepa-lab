"""Our losses must match eb_jepa's exactly (needs a local clone; set EB_JEPA_PATH to override)."""
import importlib.util
import os
from pathlib import Path

import pytest
import torch

from jepa_lab.losses import sigreg, vicreg
from jepa_lab.metrics import representation_stats

REF = Path(os.environ.get("EB_JEPA_PATH", Path.home() / "jepa-refs/eb_jepa")) / "eb_jepa/losses.py"


@pytest.mark.skipif(not REF.exists(), reason="eb_jepa clone not found")
def test_losses_match_eb_jepa():
    spec = importlib.util.spec_from_file_location("eb_losses", REF)
    ref = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ref)
    torch.manual_seed(0)
    z1, z2 = torch.randn(64, 32), torch.randn(64, 32) * 0.5
    a, b = vicreg(z1, z2, 1.0, 80.0), ref.VICRegLoss(1.0, 80.0)(z1, z2)
    torch.testing.assert_close(a["loss"], b["loss"])
    bcs = ref.BCS(lmbd=10.0)
    for step in range(3):  # eb_jepa's internal step counter == our explicit seed
        torch.testing.assert_close(sigreg(z1, z2, seed=step)["loss"], bcs(z1, z2)["loss"])


def test_collapse_diagnostics():
    torch.manual_seed(0)
    iso = representation_stats(torch.randn(2000, 16))[0]
    collapsed = representation_stats(torch.randn(2000, 1) @ torch.randn(1, 16) + 5.0)[0]
    assert iso["eff_rank"] > 14 and abs(iso["cos_mean"]) < 0.05
    assert collapsed["eff_rank"] < 1.5 and collapsed["cos_mean"] > 0.9
