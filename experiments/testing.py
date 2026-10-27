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

cnn_config = replace(cnn_config, flow_window=9, epochs=23)
gru_config = replace(gru_config, model_args=(("hidden", 256),), epochs=16)
transformer_config = replace(transformer_config, epochs=21)


def predict_segment(model: nn.Module, flows: torch.Tensor, device: torch.device) -> np.ndarray:
    """Predict a contiguous segment, starting with empty temporal context."""
    predictions = []
    if isinstance(model, FlowGRU):
        state = None
        for batch in flows.split(PREDICTION_BATCH_SIZE):
            speeds, state = model(batch.unsqueeze(0).to(device), state)
            predictions.append(speeds[0])
    elif isinstance(model, FlowTransformer):
        features = torch.cat([
            model.encoder(batch.to(device)) for batch in flows.split(PREDICTION_BATCH_SIZE)
        ])
        length = model.context_length
        prefix = min(len(features), length - 1)
        if prefix:
            predictions.append(model.predict_features(features[:prefix].unsqueeze(0))[0])
        if len(features) >= length:
            # Each full window predicts its last pair. The prefix uses shorter causal windows.
            windows = features.unfold(0, length, 1).permute(0, 2, 1)
            for batch in windows.split(PREDICTION_BATCH_SIZE):
                predictions.append(model.predict_features(batch)[:, -1])
    else:
        for batch in flows.split(PREDICTION_BATCH_SIZE):
            predictions.append(model(batch.to(device)))
    return torch.cat(predictions).cpu().numpy()


def clip_predictions(
    model: Model, video: Path, device: torch.device, config: Config | None,
) -> Iterator[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Yield pair indices, speed targets and raw predictions for a clip."""
    targets, valid = pair_labels(video.parent)
    indices = np.flatnonzero(valid)
    if isinstance(model, Baseline):
        if len(indices):
            yield indices, targets[indices].astype(np.float32), np.asarray(model.predict(len(indices)))
        return

    assert config is not None
    # Invalid pairs break temporal continuity, even within one video file.
    boundaries = np.flatnonzero(np.diff(indices) != 1) + 1
    with closing(clip_samples(video, 1, config.flow_window, crop=config.crop)) as samples:
        for segment in np.split(indices, boundaries):
            if not len(segment):
                continue
            batch = list(islice(samples, len(segment)))
            if len(batch) != len(segment):
                raise ValueError(f"Missing flow pairs in {video}")
            flows = torch.stack([flow for flow, _ in batch])
            yield segment, targets[segment].astype(np.float32), predict_segment(model, flows, device)
        if next(samples, None) is not None:
            raise ValueError(f"Unexpected extra flow pairs in {video}")


@torch.inference_mode()
def score_raw(
    name: str, model: Model, videos: list[Path], data_dir: Path, output_dir: Path,
