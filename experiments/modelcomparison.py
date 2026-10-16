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
    )
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint["state_dict"])
    training = {
        "batch_size": loader.batch_size,
        "device": device.type,
        "pairs": training_count,
        "pairs_per_second": rate,
        "best_epoch": checkpoint["best_epoch"],
        "best_validation_mse_mps2": checkpoint["best_validation_mse_mps2"],
        "validation_history": history,
    }
    # Mark the checkpoint as reusable only after all epochs have completed.
    checkpoint["training"] = training
    with atomic_output(checkpoint_path) as output:
        torch.save(checkpoint, output)
    return training


def run_fold(
    training: list[Path], validation: list[Path], fold_dir: Path,
    device: torch.device, *, configs: dict[str, Config], include_baseline: bool = True,
    workers: int = 0,
) -> FoldResult:
    """Train or restore each fold model, then score them on shared windows."""
    fold_dir.mkdir(exist_ok=True)
    metrics_path = fold_dir / "metrics.json"
    if metrics_path.exists():
        report = json.loads(metrics_path.read_text(encoding="utf-8"))
        tqdm.write(f"Using saved metrics for {fold_dir.name}")
        return report["validation"]["pairs"], report["validation"]["metrics"]

    validation_count = len(load_targets(validation, "validation", steps=VALIDATION_STEPS))
    report: dict[str, object] = {}
    train_counts: dict[int, int] = {}
    baseline = None
    if include_baseline:
        train_targets = load_targets(training, "training")
        train_counts[1] = len(train_targets)
        baseline = Baseline()
        baseline.fit(train_targets)
        report["baseline_speed_mps"] = baseline.speed
    training_runs: dict[str, dict[str, object]] = {}
    validation_loaders: dict[tuple[bool, int], DataLoader[Sample]] = {}
    models_by_preprocessing: dict[tuple[bool, int], dict[str, Model]] = {}

    for name, config in configs.items():
        steps = config.steps
        if steps not in train_counts:
            split = "training" if steps == 1 else "sequence training"
            train_counts[steps] = len(load_targets(training, split, steps=steps))
        key = (config.crop, config.flow_window)
        if key not in validation_loaders:
            validation_loaders[key] = make_batch_loader(
                DashcamDataset(
                    validation, steps=VALIDATION_STEPS, flow_window=config.flow_window, crop=config.crop,
                ),
                batch_size=VALIDATION_BATCH_SIZE, workers=workers, device=device,
            )
            models_by_preprocessing[key] = {}
        torch.manual_seed(config.seed)
        model = MODEL_CLASSES[name](**dict(config.model_args)).to(device)
        dataset = DashcamDataset(
            training, steps=steps, flow_window=config.flow_window, crop=config.crop,
            training=True, seed=config.seed,
        )
        loader = make_batch_loader(dataset, config.batch_size, workers, device)
        training_runs[name] = fit_fold_model(
            name, model, loader, validation_loaders[key], fold_dir / f"{name}.pt", device,
            training_count=train_counts[steps], validation_count=validation_count, config=config,
        )
        models_by_preprocessing[key][name] = model

    if baseline is not None:
        key = next(iter(models_by_preprocessing))
        models_by_preprocessing[key] = {"baseline": baseline, **models_by_preprocessing[key]}
    metrics = {}
    evaluation_time = 0.0
    for key, models in models_by_preprocessing.items():
        scores, rate = evaluate(
            models, validation_loaders[key], validation_count, device, desc="Validating fold models",
        )
        metrics.update(scores)
        evaluation_time += validation_count / rate
    epochs = {name: config.epochs for name, config in configs.items()}
    epoch_counts = set(epochs.values())
    report.update({
        "training": {"epochs": next(iter(epoch_counts)) if len(epoch_counts) == 1 else epochs,
                     "models": training_runs},
        "validation": {
            "device": device.type,
            "pairs": validation_count,
            "pairs_per_second": validation_count / evaluation_time,
            "metrics": metrics,
        },
    })
    write_json(metrics_path, report)
    return validation_count, metrics


def summarise(results: list[FoldResult]) -> dict[str, object]:
    """Report fold variation and errors pooled by validation pair count."""
    total = sum(count for count, _ in results)
    models = {}
    for name, model_metrics in results[0][1].items():
        models[name] = {}
        for metric in model_metrics:
            values = [metrics[name][metric] for _, metrics in results]
            models[name][metric] = {
                "mean": fmean(values),
                "std": stdev(values) if len(values) > 1 else None,
                "pooled": sum(count * metrics[name][metric] for count, metrics in results) / total,
            }
    return {"folds": len(results), "validation_pairs": total, "models": models}


def run_folds(
    folds: list[Fold], output_dir: Path, manifest: dict[str, object], *,
    configs: dict[str, Config], include_baseline: bool = True, workers: int = 0,
) -> dict[str, object]:
    """Run or resume the specified folds with their recorded settings."""
    manifest = manifest.copy()
    if workers:
        manifest["workers"] = workers
    else:
        manifest.pop("workers", None)
    prepare_output(output_dir, "folds.json", manifest)
    device = select_device()
    results: list[FoldResult] = []
    with tqdm(total=len(folds), desc="Validation folds", unit="fold") as progress:
        for fold, training, validation in folds:
            progress.set_postfix_str(f"fold {fold}")
            results.append(run_fold(
                training, validation, output_dir / f"fold-{fold}", device,
                configs=configs, include_baseline=include_baseline, workers=workers,
            ))
            progress.update()

    summary = summarise(results)
    write_json(output_dir / "summary.json", summary)
    return summary


def cross_validate(
    data_dir: Path, output_dir: Path, seed: int, *, workers: int = 0,
) -> dict[str, object]:
    """Compare the baseline and neural models within the existing training pool."""
    data_dir = data_dir.resolve()
    clip_root = comma2k19_root(data_dir)
    train_loader, _ = make_loaders(clip_root, workers=0)
    videos = train_loader.dataset.videos
    groups = [video.parent.parent.name for video in videos]
    cv = KFoldCV(
        n_splits=N_SPLITS, shuffle=True, random_state=seed, sequence_length=VALIDATION_STEPS,
    )
    tqdm.write("Assigning training routes to cross-validation folds")
    splits = list(cv.split(videos, groups=groups))
    run_configs = {name: replace(config, epochs=EPOCHS, seed=seed) for name, config in configs.items()}

    manifest: dict[str, object] = {
        "data_dir": str(data_dir),
        "n_splits": cv.get_n_splits(),
        "checkpoint_selection": "lowest_validation_mse",
        "sequence_length": VALIDATION_STEPS,
        **manifest_settings(run_configs),
        "folds": [
            {
                "fold": fold,
                "validation_routes": sorted({groups[i] for i in validation}),
                "validation_clips": [str(videos[i].relative_to(clip_root)) for i in validation],
            }
            for fold, (_, validation) in enumerate(splits, start=1)
        ],
    }
    folds = [
        (fold, [videos[i] for i in training], [videos[i] for i in validation])
        for fold, (training, validation) in enumerate(splits, start=1)
    ]
    return run_folds(folds, output_dir, manifest, configs=run_configs, workers=workers)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--seed", type=int, default=0, help="Fold assignment and initialisation seed")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--workers", type=int, default=0, help="DataLoader workers (default: 0)")
    args = parser.parse_args()
    if args.workers < 0:
        parser.error("--workers must be non-negative")
    results = cross_validate(args.data_dir, args.output_dir, args.seed, workers=args.workers)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
