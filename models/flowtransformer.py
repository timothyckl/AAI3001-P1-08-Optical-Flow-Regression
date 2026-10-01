"""Causal CNN-Transformer speed regressor for flow sequences."""

import torch
from torch import nn

from .flowcnn import SPEED_MEAN, SPEED_STD
from .flowencoder import FlowEncoder


class FlowTransformer(nn.Module):
    """Predict speed from the current and preceding flow features."""

    def __init__(
        self, feature_dim: int = 128, context_length: int = 40,
        heads: int = 4, feedforward: int = 256, dropout: float = 0.1,
        positional_embedding: bool = True,
    ) -> None:
        super().__init__()
        self.context_length = context_length
        self.encoder = FlowEncoder(feature_dim)
        # Preserve the initialisation order of the shared layers across the ablation.
        position = nn.Embedding(context_length, feature_dim)
        self.position = position if positional_embedding else None
        layer = nn.TransformerEncoderLayer(
            d_model=feature_dim, nhead=heads, dim_feedforward=feedforward,
            dropout=dropout, batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(layer, num_layers=1)
        self.head = nn.Linear(feature_dim, 1)

    def predict_features(self, features: torch.Tensor) -> torch.Tensor:
