"""Refit selected models and score raw predictions on the held-out routes."""

import argparse
from collections import Counter, defaultdict
from collections.abc import Iterator
from contextlib import closing
import csv
from dataclasses import asdict, replace
from io import TextIOWrapper
from itertools import islice
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from tqdm import tqdm

from config import Config, cnn_config, gru_config, transformer_config
from dataset import (
    DATA_DIR, DashcamDataset, clip_samples, comma2k19_root, load_targets,
    make_batch_loader, make_loaders, pair_labels,
)
from models import MODEL_CLASSES, Baseline, FlowGRU, FlowTransformer
from training import (
    Model, atomic_output, prepare_output, select_device, train_model, write_json,
)


OUTPUT_DIR = Path(__file__).resolve().parent / "testing-results"
PREDICTION_BATCH_SIZE = 256

