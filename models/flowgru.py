"""Causal CNN-GRU speed regressor for sequences of flow fields."""

import torch
from torch import nn

from .flowcnn import SPEED_MEAN, SPEED_STD
from .flowencoder import FlowEncoder


class FlowGRU(nn.Module):
    """Predict a speed sequence, carrying state between streaming batches."""

    def __init__(self, feature_dim: int = 128, hidden: int = 128, dropout: float = 0.3) -> None:
        super().__init__()
        self.encoder = FlowEncoder(feature_dim, dropout)
        self.gru = nn.GRU(feature_dim, hidden, batch_first=True)
        self.head = nn.Linear(hidden, 1)

    def forward(
        self, flows: torch.Tensor, state: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return speeds (B, T) and the state after the final frame."""
        batch, steps = flows.shape[:2]
        features = self.encoder(flows.flatten(0, 1)).reshape(batch, steps, -1)
        sequence, state = self.gru(features, state)
        speeds = self.head(sequence).squeeze(-1) * SPEED_STD + SPEED_MEAN
        return speeds, state
