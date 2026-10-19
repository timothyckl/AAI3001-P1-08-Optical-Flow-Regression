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
    "positional_embedding": {"values": (False,), "models": ("transformer",)},
}
HYPERPARAMETER_SWEEPS = {
    "flow_window": {"values": (9, 21)},
    "feature_dim": {"values": (64, 256), "models": ("cnn",)},
    "hidden": {"values": (64, 256), "models": ("gru",)},
    "heads": {"values": (2, 8), "models": ("transformer",)},
    "learning_rate": {"values": (3e-4, 3e-3), "models": ("cnn", "gru")},
    "weight_decay": {"values": (0.0, 1e-3), "models": ("cnn", "gru")},
}
OUTPUT_DIR = Path(__file__).resolve().parent / "ablation-results"


def load_reference(comparison_dir: Path) -> dict:
    """Check that the reference used the current default protocol."""
    path = comparison_dir / "folds.json"
    if not path.is_file():
        raise ValueError(f"Expected the saved five-fold model comparison at {path}")
    reference = json.loads(path.read_text(encoding="utf-8"))
