"""Run ablations and hyperparameter sweeps on the saved model-comparison folds."""

import argparse
from dataclasses import replace
import json
from pathlib import Path

from config import configs
from dataset import comma2k19_root, make_loaders
from training import VALIDATION_STEPS, write_json

from .modelcomparison import (
    EPOCHS, N_SPLITS, Fold, FoldResult, manifest_settings, run_folds, summarise,
)


ABLATIONS = {
    "crop": {"values": (False,)},
    "spatial_pool": {"values": (True,), "models": ("cnn",)},
    "augmentation": {"values": (False,)},
