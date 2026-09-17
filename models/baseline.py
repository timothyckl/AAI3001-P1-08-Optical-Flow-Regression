"""Constant-speed reference model."""

from collections.abc import Sequence

import torch


class Baseline:
    """Mean predictor baseline."""
    def __init__(self) -> None:
        self.speed: float | None = None

    def fit(self, speeds: Sequence[float] | torch.Tensor) -> None:
        """Fit the mean speed from a sequence or a tensor of targets."""
        count = speeds.numel() if isinstance(speeds, torch.Tensor) else len(speeds)
        if count == 0:
            raise ValueError("training speeds cannot be empty")
        if isinstance(speeds, torch.Tensor):
            dtype = speeds.dtype if speeds.is_floating_point() else torch.get_default_dtype()
            self.speed = speeds.mean(dtype=dtype).item()
        else:
            self.speed = sum(speeds) / count

    def _fitted_speed(self) -> float:
        if self.speed is None:
