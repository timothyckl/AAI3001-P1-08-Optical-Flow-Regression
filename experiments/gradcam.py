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
