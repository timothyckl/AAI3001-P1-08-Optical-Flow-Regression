"""Compare the four speed estimators with five-fold route-disjoint validation."""

import argparse
from dataclasses import asdict, replace
import json
from math import isfinite
from pathlib import Path
from statistics import fmean, stdev

import torch
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from config import Config, configs
from dataset import (
    DATA_DIR, DashcamDataset, Sample, comma2k19_root, load_targets, make_batch_loader, make_loaders,
)
from kfoldcv import KFoldCV
from models import MODEL_CLASSES, Baseline
from training import (
    VALIDATION_BATCH_SIZE, VALIDATION_STEPS, Model,
    atomic_output, evaluate, prepare_output, select_device, train_model, write_json,
)


N_SPLITS = 5
EPOCHS = 30
OUTPUT_DIR = Path(__file__).resolve().parent / "model-comparison-results"
FoldResult = tuple[int, dict[str, dict[str, float]]]
Fold = tuple[int, list[Path], list[Path]]


def manifest_settings(configs: dict[str, Config]) -> dict[str, object]:
    """Record the actual settings, retaining the format of existing runs."""
    by_model: dict[str, dict[str, object]] = {}
    shapes = {}
    for name, config in configs.items():
        fields = asdict(config)
        shapes[name] = {"steps": fields.pop("steps"), "batch_size": fields.pop("batch_size")}
        fields["model_args"] = dict(config.model_args)
        by_model[name] = fields

    first = next(iter(by_model.values()))
    settings = dict(first)
    if settings["crop"] is True:
        del settings["crop"]
    if not settings["model_args"]:
        del settings["model_args"]
    settings["models"] = shapes
