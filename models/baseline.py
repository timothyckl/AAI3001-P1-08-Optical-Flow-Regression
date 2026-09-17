"""Constant-speed reference model."""

from collections.abc import Sequence

import torch


class Baseline:
    """Mean predictor baseline."""
    def __init__(self) -> None:
        self.speed: float | None = None

    def fit(self, speeds: Sequence[float] | torch.Tensor) -> None:
