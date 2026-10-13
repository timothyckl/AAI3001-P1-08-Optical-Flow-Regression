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
        if y is not None and len(y) != len(X):
            raise ValueError("X and y must have the same length")
        if len(set(groups)) < self.n_splits:
            raise ValueError("Need at least as many routes as folds")

        pairs_by_route: Counter[str] = Counter()
        for video, route in zip(X, groups, strict=True):
            _, valid = pair_labels(video.parent, steps=self.sequence_length)
            pairs_by_route[route] += int(valid.sum())

        routes_by_vehicle: dict[str, list[str]] = defaultdict(list)
        for route in sorted(pairs_by_route):
            routes_by_vehicle[route.split("|", 1)[0]].append(route)

        route_fold: dict[str, int] = {}
        fold_pairs = [0] * self.n_splits
        rng = Random(self.random_state)
        for routes in routes_by_vehicle.values():
            if self.shuffle:
                rng.shuffle(routes)
            routes.sort(key=pairs_by_route.__getitem__, reverse=True)
            vehicle_pairs = [0] * self.n_splits
            vehicle_route_counts = [0] * self.n_splits
            for route in routes:
                fold = min(
                    range(self.n_splits),
                    key=lambda i: (vehicle_pairs[i], fold_pairs[i], vehicle_route_counts[i]),
                )
                route_fold[route] = fold
                vehicle_pairs[fold] += pairs_by_route[route]
                fold_pairs[fold] += pairs_by_route[route]
                vehicle_route_counts[fold] += 1

        if any(count == 0 for count in fold_pairs):
            raise ValueError("Every fold needs scoreable validation pairs")

        assignments = np.array([route_fold[route] for route in groups])
        for fold in range(self.n_splits):
            yield np.flatnonzero(assignments != fold), np.flatnonzero(assignments == fold)
