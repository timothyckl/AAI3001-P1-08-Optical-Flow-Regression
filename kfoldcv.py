"""Route-disjoint cross-validation splits for dashcam clips."""

from collections import Counter, defaultdict
from collections.abc import Iterator, Sequence, Sized
from pathlib import Path
from random import Random

import numpy as np

from dataset import pair_labels


class KFoldCV:
    """Yield clip indices balanced by scoreable pairs per vehicle."""

    def __init__(
        self, n_splits: int = 5, *, shuffle: bool = False, random_state: int | None = None,
        sequence_length: int = 40,
    ) -> None:
        if n_splits < 2:
            raise ValueError("n_splits must be at least 2")
        if sequence_length < 1:
            raise ValueError("sequence_length must be at least 1")
        self.n_splits = n_splits
        self.shuffle = shuffle
        self.random_state = random_state
        self.sequence_length = sequence_length

    def get_n_splits(
        self, X: Sequence[Path] | None = None, y: Sized | None = None,
        groups: Sequence[str] | None = None,
    ) -> int:
        return self.n_splits

    def split(
        self, X: Sequence[Path], y: Sized | None = None, groups: Sequence[str] | None = None,
    ) -> Iterator[tuple[np.ndarray, np.ndarray]]:
        """Yield training and validation indices, keeping each route together."""
        if groups is None or len(groups) != len(X):
            raise ValueError("Provide one route ID per clip")
