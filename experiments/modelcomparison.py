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
    # Preserve model-specific settings when they cannot be represented by shared fields.
    if any(fields != first for fields in by_model.values()):
        settings["model_settings"] = by_model
    return settings


def fit_fold_model(
    name: str, model: nn.Module, loader: DataLoader[Sample],
    validation_loader: DataLoader[Sample], checkpoint_path: Path, device: torch.device,
    *, training_count: int, validation_count: int, config: Config,
) -> dict[str, object]:
    """Validate each epoch and leave the model at its best validation checkpoint."""
    epochs = config.epochs
    if epochs is None or epochs < 1:
        raise ValueError(f"Set a positive epoch count for {name}")
    if checkpoint_path.exists():
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        if "training" in checkpoint:
            model.load_state_dict(checkpoint["state_dict"])
            tqdm.write(f"Restored {name} from {checkpoint_path.parent.name}")
            return checkpoint["training"]

    history: list[dict[str, float | int]] = []
    best_mse = float("inf")

    def validate_epoch(epoch: int) -> None:
        nonlocal best_mse
        metrics, _ = evaluate(
            {name: model}, validation_loader, validation_count, device,
            desc=f"{name} validation {epoch}/{epochs}",
        )
        scores = metrics[name]
        if not all(isfinite(value) for value in scores.values()):
            raise ValueError(f"{name} produced a non-finite validation metric in epoch {epoch}")
        history.append({"epoch": epoch, **scores})
        if scores["mse_mps2"] < best_mse:
            best_mse = scores["mse_mps2"]
            with atomic_output(checkpoint_path) as output:
                torch.save({
                    "state_dict": model.state_dict(),
                    "best_epoch": epoch,
                    "best_validation_mse_mps2": best_mse,
                }, output)

    rate = train_model(
        name, model, loader, training_count, config.steps, device,
        epochs=epochs, on_epoch_end=validate_epoch,
        learning_rate=config.learning_rate, weight_decay=config.weight_decay,
        augmentation=config.augmentation,
