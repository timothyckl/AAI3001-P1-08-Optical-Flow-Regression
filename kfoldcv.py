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
