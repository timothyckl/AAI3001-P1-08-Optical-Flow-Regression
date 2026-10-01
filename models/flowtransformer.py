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
