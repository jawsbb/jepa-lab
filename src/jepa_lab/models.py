"""Encoder + projector of the EB-JEPA CIFAR-10 image example (a JEA: no predictor)."""

import torch.nn as nn
import torchvision


class ResNet18(nn.Module):
    """ResNet-18 with a CIFAR stem: x [B,3,32,32] -> h [B,512].

    Identical to eb_jepa examples/image_jepa/main.py, including conv1 padding=2
    (a 3x3/stride-1 conv with padding 2 yields 34x34 maps; kept for fidelity).
    No maxpool, so spatial path is 34 -> 34 -> 17 -> 9 -> 5, then global avg pool.
    """

    def __init__(self):
        super().__init__()
        self.backbone = torchvision.models.resnet18()
        self.backbone.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=2, bias=False)
        self.backbone.maxpool = nn.Identity()
        self.backbone.fc = nn.Identity()
        self.dim = 512

    def forward(self, x):
        return self.backbone(x)


def projector(in_dim, hidden_dim, out_dim):
    """h [B,in] -> z [B,out]. The SSL loss is applied on z; downstream eval uses h."""
    return nn.Sequential(
        nn.Linear(in_dim, hidden_dim), nn.BatchNorm1d(hidden_dim), nn.ReLU(),
        nn.Linear(hidden_dim, hidden_dim), nn.BatchNorm1d(hidden_dim), nn.ReLU(),
        nn.Linear(hidden_dim, out_dim),
    )


class JEA(nn.Module):
    def __init__(self, proj_hidden_dim=2048, proj_output_dim=2048):
        super().__init__()
        self.encoder = ResNet18()
        self.projector = projector(self.encoder.dim, proj_hidden_dim, proj_output_dim)

    def forward(self, x):
        h = self.encoder(x)
        return h, self.projector(h)
