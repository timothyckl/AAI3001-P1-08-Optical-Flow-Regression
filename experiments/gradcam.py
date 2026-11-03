"""Explain held-out CNN-GRU predictions with signed Grad-CAM."""

import argparse
from contextlib import closing
import csv
from dataclasses import asdict, dataclass
from hashlib import sha256
from itertools import islice
import json
from math import isfinite
from pathlib import Path

import cv2
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.figure import Figure
import numpy as np
import torch
from tqdm import tqdm

from config import Config
from dataset import CROP_ROWS, align_frame, clip_samples, comma2k19_root, pair_labels, read_frame
from models import FlowGRU
from training import atomic_output, write_json

from .testing import OUTPUT_DIR as TEST_DIR, PREDICTION_BATCH_SIZE


OUTPUT_DIR = Path(__file__).resolve().parent / "gradcam-results"
PAIR_STRIDE = 20


@dataclass(frozen=True)
class Example:
    clip: str
    previous_frame: int
    segment_start: int
    target_mps: float
    raw_mps: float

    @property
    def error(self) -> float:
        return self.raw_mps - self.target_mps


def select_examples(
    predictions: Path, test_clips: set[str], history: int,
) -> dict[str, tuple[Example, int]]:
    """Select the median absolute-error example from each original group."""
    groups: dict[str, list[Example]] = {"lower-error": [], "underestimation": []}
    clip = ""
    previous_frame = -1
    segment_start = 0
    with predictions.open(newline="", encoding="utf-8") as stream:
        for row in tqdm(csv.DictReader(stream), desc="Reading held-out predictions", unit="pair"):
            pair = int(row["previous_frame"])
            if row["clip"] not in test_clips or pair < 0 or int(row["current_frame"]) != pair + 1:
                raise ValueError(f"Invalid held-out frame pair in {predictions}")
            if row["clip"] != clip or pair != previous_frame + 1:
                clip = row["clip"]
                segment_start = pair
            previous_frame = pair
            offset = pair - segment_start
            if offset < history or (offset - history) % PAIR_STRIDE:
                continue
            example = Example(clip, pair, segment_start, float(row["target_mps"]), float(row["raw_mps"]))
            if not isfinite(example.target_mps) or not isfinite(example.raw_mps):
                raise ValueError(f"Non-finite prediction or target in {predictions}")
            if abs(example.error) <= 0.5 and example.target_mps >= 5:
                groups["lower-error"].append(example)
            if example.error <= -5:
                groups["underestimation"].append(example)

    selected = {}
    for name, candidates in groups.items():
        if not candidates:
            raise ValueError(f"No {name} candidates in {predictions}")
        candidates.sort(key=lambda example: abs(example.error))
        selected[name] = candidates[len(candidates) // 2], len(candidates)
    return selected


@torch.no_grad()
def replay_pair(
    model: FlowGRU, video: Path, example: Example, config: Config,
