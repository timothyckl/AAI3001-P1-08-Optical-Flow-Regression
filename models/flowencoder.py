"""Encode dense optical-flow fields into feature vectors."""

import torch
from torch import nn


FLOW_STD = 3.0


def _block(in_channels: int, out_channels: int, kernel: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel, stride=2, padding=kernel // 2, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
    )


class FlowEncoder(nn.Module):
    """Encode a (B, 2, 64, 160) raw flow batch into feature vectors."""

    def __init__(
        self, feature_dim: int = 128, dropout: float = 0.3,
        spatial_pool: bool = False,
    ) -> None:
        super().__init__()
        self.features = nn.Sequential(
            _block(2, 32, 5),
            _block(32, 64, 3),
            _block(64, 96, 3),
            _block(96, 128, 3),
        )
        projection = [
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(128 if spatial_pool else 128 * 4 * 10, feature_dim),
            nn.ReLU(inplace=True),
        ]
        if spatial_pool:
            projection.insert(0, nn.AdaptiveAvgPool2d(1))
        self.project = nn.Sequential(*projection)

    def forward(self, flows: torch.Tensor) -> torch.Tensor:
        return self.project(self.features(flows / FLOW_STD))
