"""Per-frame CNN speed regressor."""

import torch
from torch import nn

from .flowencoder import FlowEncoder


SPEED_MEAN = 12.0
SPEED_STD = 8.0


class FlowCNN(nn.Module):
    """Predict one speed for each raw flow field in a batch."""

    def __init__(
        self, feature_dim: int = 128, dropout: float = 0.3,
        spatial_pool: bool = False,
    ) -> None:
        super().__init__()
        self.encoder = FlowEncoder(feature_dim, dropout, spatial_pool)
        self.head = nn.Linear(feature_dim, 1)

    def forward(self, flows: torch.Tensor) -> torch.Tensor:
        return self.head(self.encoder(flows)).squeeze(-1) * SPEED_STD + SPEED_MEAN
