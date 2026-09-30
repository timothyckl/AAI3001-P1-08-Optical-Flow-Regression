"""Causal CNN-GRU speed regressor for sequences of flow fields."""

import torch
from torch import nn

from .flowcnn import SPEED_MEAN, SPEED_STD
from .flowencoder import FlowEncoder


class FlowGRU(nn.Module):
    """Predict a speed sequence, carrying state between streaming batches."""

    def __init__(self, feature_dim: int = 128, hidden: int = 128, dropout: float = 0.3) -> None:
        super().__init__()
