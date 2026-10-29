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
    device: torch.device, config: Config | None = None,
) -> dict[str, object]:
    """Save raw predictions and compute pair-weighted errors by vehicle."""
    if isinstance(model, nn.Module):
        model.eval()
    counts: Counter[str] = Counter()
    absolute_error: dict[str, float] = defaultdict(float)
    squared_error: dict[str, float] = defaultdict(float)

    with atomic_output(output_dir / f"{name}-predictions.csv") as output:
        with TextIOWrapper(output, encoding="utf-8", newline="") as text:
            writer = csv.writer(text)
            writer.writerow(("clip", "vehicle", "previous_frame", "current_frame", "target_mps", "raw_mps"))
            for video in tqdm(videos, desc=f"{name} held-out test", unit="clip"):
                vehicle = video.parent.parent.name.split("|", 1)[0]
                relative = video.relative_to(data_dir).as_posix()
                for indices, targets, raw in clip_predictions(model, video, device, config):
                    if raw.shape != targets.shape or not np.isfinite(raw).all():
                        raise ValueError(f"Invalid predictions for {name} in {video}")
                    error = raw.astype(np.float64) - targets
                    counts[vehicle] += len(indices)
                    absolute_error[vehicle] += float(np.abs(error).sum())
                    squared_error[vehicle] += float(np.square(error).sum())
                    writer.writerows(
                        (relative, vehicle, index, index + 1, target, prediction)
                        for index, target, prediction in zip(indices, targets, raw, strict=True)
                    )
            if not counts:
                raise ValueError("The held-out routes contain no usable frame pairs")

    pairs = counts.total()
    return {
        "pairs": pairs,
        "mae_mps": sum(absolute_error.values()) / pairs,
        "mse_mps2": sum(squared_error.values()) / pairs,
        "by_vehicle": {
            vehicle: {
                "pairs": count,
                "mae_mps": absolute_error[vehicle] / count,
                "mse_mps2": squared_error[vehicle] / count,
            }
            for vehicle, count in sorted(counts.items())
        },
    }


def run_test(
    data_dir: Path, output_dir: Path, configs: dict[str, Config], *, workers: int = 0,
) -> dict[str, object]:
    """Refit on all training routes and evaluate each model once per held-out pair."""
    for name, config in configs.items():
        if config.epochs is None or config.epochs < 1:
            raise ValueError(f"Set the refit epoch count for {name} in experiments/testing.py")

    data_dir = data_dir.resolve()
    clip_root = comma2k19_root(data_dir)
    train_loader, test_loader = make_loaders(clip_root, workers=0)
    training = train_loader.dataset.videos
    held_out = test_loader.dataset.videos
    manifest = {
        "data_dir": str(data_dir),
        "training_clips": [video.relative_to(clip_root).as_posix() for video in training],
        "test_clips": [video.relative_to(clip_root).as_posix() for video in held_out],
        "configs": {name: {**asdict(config), "model_args": dict(config.model_args)}
                    for name, config in configs.items()},
    }
    if workers:
        manifest["workers"] = workers
    prepare_output(output_dir, "settings.json", manifest)
    device = select_device()
    targets = load_targets(training, "training")
    train_counts = {1: len(targets)}
    baseline = Baseline()
    baseline.fit(targets)
    metrics = {"baseline": score_raw("baseline", baseline, held_out, clip_root, output_dir, device)}
    pairs = metrics["baseline"]["pairs"]

    for name, config in configs.items():
        assert config.epochs is not None
        torch.manual_seed(config.seed)
        model = MODEL_CLASSES[name](**dict(config.model_args)).to(device)
        checkpoint = output_dir / f"{name}.pt"
        if checkpoint.exists():
            model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
            tqdm.write(f"Restored {name} refit from {checkpoint.name}")
        else:
            if config.steps not in train_counts:
                train_counts[config.steps] = len(load_targets(training, "training", steps=config.steps))
            loader = make_batch_loader(
                DashcamDataset(
                    training, steps=config.steps, flow_window=config.flow_window, crop=config.crop,
                    training=True, seed=config.seed,
                ),
                batch_size=config.batch_size, workers=workers, device=device,
            )
            train_model(
                name, model, loader, train_counts[config.steps], config.steps, device,
                epochs=config.epochs, learning_rate=config.learning_rate, weight_decay=config.weight_decay,
                augmentation=config.augmentation,
            )
            with atomic_output(checkpoint) as output:
                torch.save(model.state_dict(), output)
        metrics[name] = score_raw(name, model, held_out, clip_root, output_dir, device, config)
        if metrics[name]["pairs"] != pairs:
            raise ValueError(f"Scored pair counts differ for {name}")

    report = {"baseline_speed_mps": baseline.speed, "models": metrics}
    write_json(output_dir / "metrics.json", report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--workers", type=int, default=0, help="Refit DataLoader workers (default: 0)")
    args = parser.parse_args()
    if args.workers < 0:
        parser.error("--workers must be non-negative")
    configs = {"cnn": cnn_config, "gru": gru_config, "transformer": transformer_config}
    print(json.dumps(run_test(args.data_dir, args.output_dir, configs, workers=args.workers), indent=2))


if __name__ == "__main__":
    main()
