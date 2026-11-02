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
