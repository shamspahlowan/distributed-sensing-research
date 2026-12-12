"""Small 1-D CNN for raw I/Q input, in the spirit of O'Shea et al. 2016 but with batch norm
and global pooling so it trains in a minute on a laptop."""

import torch
from torch import nn


class IQNet(nn.Module):
    def __init__(self, n_classes, width=64):
        super().__init__()

        def block(c_in, c_out):
            return nn.Sequential(nn.Conv1d(c_in, c_out, 7, padding=3), nn.BatchNorm1d(c_out), nn.ReLU())

        self.features = nn.Sequential(
            block(2, width),
            block(width, width),
            nn.MaxPool1d(2),
            block(width, 2 * width),
            block(2 * width, 2 * width),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
        )
        self.head = nn.Linear(2 * width, n_classes)

    def forward(self, x):
        return self.head(self.features(x))


class PointNet(nn.Module):
    """PointNet classifier (Qi et al. 2017). Input (batch, points, 3), any number of points.

    shortcut: no T-Net alignment networks (the paper credits them with about 2 points of
    accuracy); add them only if the absolute number starts to matter.
    """

    def __init__(self, n_classes, dropout=0.3):
        super().__init__()

        def shared(c_in, c_out):  # the same small MLP applied to every point (1x1 conv)
            return nn.Sequential(nn.Conv1d(c_in, c_out, 1), nn.BatchNorm1d(c_out), nn.ReLU())

        def fc(c_in, c_out):
            return nn.Sequential(nn.Linear(c_in, c_out), nn.BatchNorm1d(c_out), nn.ReLU(), nn.Dropout(dropout))

        self.per_point = nn.Sequential(shared(3, 64), shared(64, 64), shared(64, 64), shared(64, 128), shared(128, 1024))
        self.head = nn.Sequential(fc(1024, 512), fc(512, 256), nn.Linear(256, n_classes))

    def forward(self, x):
        features = self.per_point(x.transpose(1, 2))  # (batch, 1024, points)
        return self.head(features.max(dim=2).values)  # max over points: order no longer matters


def device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")
