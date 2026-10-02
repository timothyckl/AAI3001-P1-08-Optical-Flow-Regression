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
        """Regress each step using only features at or before that step."""
        steps = features.shape[1]
        if not 1 <= steps <= self.context_length:
            raise ValueError("sequence length must be within the context length")
        if self.position is not None:
            positions = torch.arange(steps, device=features.device)
            features = features + self.position(positions)
        mask = torch.ones(steps, steps, device=features.device, dtype=torch.bool).triu(1)
        sequence = self.transformer(features, mask=mask)
        return self.head(sequence).squeeze(-1) * SPEED_STD + SPEED_MEAN

    def forward(self, flows: torch.Tensor) -> torch.Tensor:
        batch, steps = flows.shape[:2]
        features = self.encoder(flows.flatten(0, 1)).reshape(batch, steps, -1)
        return self.predict_features(features)
