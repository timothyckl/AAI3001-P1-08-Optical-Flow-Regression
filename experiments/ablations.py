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
    run_configs = {
        name: replace(config, epochs=EPOCHS, seed=reference["seed"])
        for name, config in configs.items()
    }
    expected = {
        "n_splits": N_SPLITS,
        "checkpoint_selection": "lowest_validation_mse",
        "sequence_length": VALIDATION_STEPS,
        **manifest_settings(run_configs),
    }
    if any(reference.get(key) != value for key, value in expected.items()) or not reference.get("crop", True):
        raise ValueError(f"Use the default 30-epoch model comparison as the reference: {path}")
    return reference


def saved_folds(data_dir: Path, entries: list[dict]) -> list[Fold]:
    """Restore and verify the exact route and clip membership of each fold."""
    clip_root = comma2k19_root(data_dir)
    train_loader, _ = make_loaders(clip_root, workers=0)
    videos = train_loader.dataset.videos
    folds: list[Fold] = []
    seen_routes: set[str] = set()
    all_routes = {video.parent.parent.name for video in videos}
    if [entry["fold"] for entry in entries] != list(range(1, N_SPLITS + 1)):
        raise ValueError("The reference must contain all five numbered folds")

    for entry in entries:
        fold = entry["fold"]
        routes = set(entry["validation_routes"])
        if not routes or not routes <= all_routes or routes & seen_routes:
            raise ValueError(f"Invalid or overlapping validation routes for fold {fold}")
        seen_routes.update(routes)
        training = [video for video in videos if video.parent.parent.name not in routes]
        validation = [video for video in videos if video.parent.parent.name in routes]
        clips = [video.relative_to(clip_root).as_posix() for video in validation]
        if sorted(clips) != sorted(entry["validation_clips"]):
            raise ValueError(f"Validation clips differ from the reference in fold {fold}")
        folds.append((fold, training, validation))
    if seen_routes != all_routes:
        raise ValueError("The saved folds do not cover the current training routes")
    return folds


def reference_differences(
    comparison_dir: Path, output_dir: Path, folds: list[Fold], model_names: tuple[str, ...],
) -> dict[str, object]:
    """Compare the variant with the reference on the same scored fold pairs."""
    differences = []
    matched: list[FoldResult] = []
    pending = []
    for fold, _, _ in folds:
        reference_path = comparison_dir / f"fold-{fold}" / "metrics.json"
        if not reference_path.is_file():
            pending.append(fold)
            continue
        report_path = output_dir / f"fold-{fold}" / "metrics.json"
        reference = json.loads(reference_path.read_text(encoding="utf-8"))["validation"]
        variant = json.loads(report_path.read_text(encoding="utf-8"))["validation"]
        if variant["pairs"] != reference["pairs"]:
            raise ValueError(f"Scored pair counts differ for fold {fold}")
        scores = {
            name: {
                metric: value - reference["metrics"][name][metric]
                for metric, value in variant["metrics"][name].items()
            }
            for name in model_names
        }
        differences.append({"fold": fold, "pairs": variant["pairs"], "metrics": scores})
        matched.append((variant["pairs"], scores))

    return {
        "comparison_dir": str(comparison_dir),
        "pending_folds": pending,
        "folds": differences,
        "summary": summarise(matched) if matched else None,
    }


def main() -> None:
    options = ABLATIONS | HYPERPARAMETER_SWEEPS
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--comparison-dir", type=Path, required=True, help="Saved 30-epoch reference run")
    parser.add_argument("--data-dir", type=Path, help="Use this data path for the reference clips")
    parser.add_argument(
        "--ablation", choices=options, required=True,
        help="Ablation or hyperparameter sweep setting",
    )
    parser.add_argument("--value", type=float, required=True)
    parser.add_argument("--model", choices=configs, help="Run only this applicable model")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--workers", type=int, default=0, help="DataLoader workers (default: 0)")
    args = parser.parse_args()
    if args.workers < 0:
        parser.error("--workers must be non-negative")

    parameter = args.ablation
    option = options[parameter]
    values = option["values"]
    if args.value not in values:
        parser.error(f"--value for {parameter} must be one of {', '.join(f'{value:g}' for value in values)}")
    value = next(value for value in values if value == args.value)
    model_names = option.get("models", tuple(configs))
    if args.model is not None:
        if args.model not in model_names:
            parser.error(f"{parameter} applies to {', '.join(model_names)}")
        model_names = (args.model,)

    run_name = f"{parameter.replace('_', '-')}-{value:g}"
    if args.model is not None:
        run_name = f"{run_name}-{args.model}"
    output_dir = args.output_dir or OUTPUT_DIR / run_name
    comparison_dir = args.comparison_dir.resolve()

    reference = load_reference(comparison_dir)
    run_configs = {}
    for name in model_names:
        config = replace(configs[name], epochs=EPOCHS, seed=reference["seed"])
        if parameter in ("feature_dim", "spatial_pool", "hidden", "positional_embedding", "heads"):
            model_args = dict(config.model_args)
            model_args[parameter] = value
            run_configs[name] = replace(config, model_args=tuple(model_args.items()))
        else:
            run_configs[name] = replace(config, **{parameter: value})

    data_dir = (args.data_dir or Path(reference["data_dir"])).resolve()
    folds = saved_folds(data_dir, reference["folds"])
    if parameter == "augmentation":
        folds = [fold for fold in folds if fold[0] == 3]
    fold_ids = {fold[0] for fold in folds}
    first = next(iter(run_configs.values()))
    manifest = {
        **{key: value for key, value in reference.items() if key != "model_settings"},
        "data_dir": str(data_dir),
        "n_splits": len(folds),
        "ablation": {"parameter": parameter, "value": value},
        "crop": first.crop,
        "model_args": dict(first.model_args),
        **manifest_settings(run_configs),
        "folds": [entry for entry in reference["folds"] if entry["fold"] in fold_ids],
    }
    summary = run_folds(
        folds, output_dir, manifest, configs=run_configs, include_baseline=False, workers=args.workers,
    )
    summary["delta_from_reference"] = reference_differences(
        comparison_dir, output_dir, folds, model_names,
    )
    write_json(output_dir / "summary.json", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
