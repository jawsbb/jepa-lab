"""CIFAR-10 splits and SSL augmentations.

Protocol: the 50k official train images are split once (fixed split_seed, independent of
the run seed) into 45k `train` (SSL + probe fitting) and 5k `val` (model/HP selection).
The 10k official test images are only used for final reporting.
SSL pretraining never sees labels: TwoViews drops them.
"""

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset, Subset
from torchvision import transforms as T
from torchvision.datasets import CIFAR10

DATA_DIR = Path(__file__).resolve().parents[2] / "data"
MEAN, STD = (0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)  # values used by eb_jepa


def ssl_transform():
    # Same augmentations, parameters and order as eb_jepa examples/image_jepa/dataset.py
    # (there written as custom wrappers; these torchvision ops are the same distributions).
    return T.Compose([
        T.RandomResizedCrop(32, scale=(0.2, 1.0)),
        T.RandomApply([T.ColorJitter(0.4, 0.4, 0.2, 0.1)], p=0.8),
        T.RandomGrayscale(p=0.2),
        T.RandomSolarize(threshold=128, p=0.1),
        T.RandomHorizontalFlip(p=0.5),
        T.ToTensor(),
        T.Normalize(MEAN, STD),
    ])


def split_indices(n=50_000, val_size=5_000, split_seed=0):
    perm = torch.randperm(n, generator=torch.Generator().manual_seed(split_seed)).tolist()
    return perm[val_size:], perm[:val_size]  # train, val


class TwoViews(Dataset):
    """Returns two independent augmentations of the same image, and no label."""

    def __init__(self, base, transform):
        self.base, self.transform = base, transform

    def __len__(self):
        return len(self.base)

    def __getitem__(self, i):
        img, _ = self.base[i]  # label discarded on purpose
        return self.transform(img), self.transform(img)


def ssl_datasets(val_size=5_000, split_seed=0):
    full = CIFAR10(DATA_DIR, train=True, download=True)
    tr, va = split_indices(len(full), val_size, split_seed)
    t = ssl_transform()
    return TwoViews(Subset(full, tr), t), TwoViews(Subset(full, va), t)


def fixed_views(ds, seed=0):
    """Materialize one augmented view pair per image, with a fixed seed and isolated RNG, so the
    val SSL loss is measured on identical inputs at every evaluation. -> (v1, v2) [N,3,32,32] CPU."""
    with torch.random.fork_rng():
        torch.manual_seed(seed)
        pairs = [ds[i] for i in range(len(ds))]
    return tuple(torch.stack(v) for v in zip(*pairs))


def eval_arrays(val_size=5_000, split_seed=0):
    """Un-augmented, normalized images + labels for train/val/test: {split: (x [N,3,32,32], y [N])}.

    Kept as CPU tensors (60k x 3 x 32 x 32 floats ~ 0.7 GB); encoded batch by batch on GPU.
    """
    full = CIFAR10(DATA_DIR, train=True, download=True)
    test = CIFAR10(DATA_DIR, train=False, download=True)
    tr, va = split_indices(len(full), val_size, split_seed)
    mean, std = torch.tensor(MEAN).view(1, 3, 1, 1), torch.tensor(STD).view(1, 3, 1, 1)

    def prep(data, targets):
        x = torch.from_numpy(np.ascontiguousarray(data)).permute(0, 3, 1, 2).float() / 255
        return (x - mean) / std, torch.tensor(targets)

    x, y = prep(full.data, full.targets)
    return {"train": (x[tr], y[tr]), "val": (x[va], y[va]), "test": prep(test.data, test.targets)}
