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
PAIR_STRIDE = 20


@dataclass(frozen=True)
class Example:
    clip: str
    previous_frame: int
    segment_start: int
    target_mps: float
    raw_mps: float

    @property
    def error(self) -> float:
        return self.raw_mps - self.target_mps


def select_examples(
    predictions: Path, test_clips: set[str], history: int,
) -> dict[str, tuple[Example, int]]:
    """Select the median absolute-error example from each original group."""
    groups: dict[str, list[Example]] = {"lower-error": [], "underestimation": []}
    clip = ""
    previous_frame = -1
    segment_start = 0
    with predictions.open(newline="", encoding="utf-8") as stream:
        for row in tqdm(csv.DictReader(stream), desc="Reading held-out predictions", unit="pair"):
            pair = int(row["previous_frame"])
            if row["clip"] not in test_clips or pair < 0 or int(row["current_frame"]) != pair + 1:
                raise ValueError(f"Invalid held-out frame pair in {predictions}")
            if row["clip"] != clip or pair != previous_frame + 1:
                clip = row["clip"]
                segment_start = pair
            previous_frame = pair
            offset = pair - segment_start
            if offset < history or (offset - history) % PAIR_STRIDE:
                continue
            example = Example(clip, pair, segment_start, float(row["target_mps"]), float(row["raw_mps"]))
            if not isfinite(example.target_mps) or not isfinite(example.raw_mps):
                raise ValueError(f"Non-finite prediction or target in {predictions}")
            if abs(example.error) <= 0.5 and example.target_mps >= 5:
                groups["lower-error"].append(example)
            if example.error <= -5:
                groups["underestimation"].append(example)

    selected = {}
    for name, candidates in groups.items():
        if not candidates:
            raise ValueError(f"No {name} candidates in {predictions}")
        candidates.sort(key=lambda example: abs(example.error))
        selected[name] = candidates[len(candidates) // 2], len(candidates)
    return selected


@torch.no_grad()
def replay_pair(
    model: FlowGRU, video: Path, example: Example, config: Config,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Rebuild the state from the same contiguous valid segment as held-out testing."""
    start, pair = example.segment_start, example.previous_frame
    targets, valid = pair_labels(video.parent)
    if (
        not 0 <= start <= pair < len(valid)
        or not valid[start:pair + 1].all()
        or (start > 0 and valid[start - 1])
        or not np.isclose(targets[pair], example.target_mps, atol=1e-5, rtol=0)
    ):
        raise ValueError(f"Saved prediction does not match frame labels in {video}")

    preceding = int(valid[:start].sum())
    state = None
    with closing(clip_samples(video, 1, config.flow_window, crop=config.crop)) as samples:
        history = islice(samples, preceding, preceding + pair - start)
        while batch := list(islice(history, PREDICTION_BATCH_SIZE)):
            flows = torch.stack([flow for flow, _ in batch])
            _, state = model(flows.unsqueeze(0), state)
        current = next(samples, None)
    if current is None:
        raise ValueError(f"Missing optical flow for pair {pair} in {video}")
    return current[0], state


def signed_grad_cam(
    model: FlowGRU, flow: torch.Tensor, state: torch.Tensor | None,
) -> tuple[float, np.ndarray, dict[str, float]]:
    """Attribute predicted speed to the final encoder maps with GRU history fixed."""
    activations: list[torch.Tensor] = []
    layer = model.encoder.features
    hook = layer.register_forward_hook(lambda _layer, _inputs, output: activations.append(output))
    pair = flow[None, None]
    try:
        target = model(pair, state)[0][0, -1]
        activation = activations[-1]
        gradient, = torch.autograd.grad(target, activation)
    finally:
        hook.remove()

    weights = gradient.mean(dim=(-2, -1), keepdim=True)
    cam = (weights * activation).sum(dim=1)[0].detach()
    magnitude = float(gradient.norm())
    if cam.shape != (4, 10) or not torch.isfinite(cam).all() or not isfinite(magnitude) or magnitude == 0:
        raise ValueError("Invalid signed Grad-CAM map or target gradient")

    # A smaller perturbation can stay within the same ReLU region.
    unit = gradient / magnitude
    for epsilon in (0.01, 0.005, 0.0025):
        predictions = []
        for direction in (-1, 1):
            hook = layer.register_forward_hook(
                lambda _layer, _inputs, output: output + direction * epsilon * unit,
            )
            try:
                with torch.no_grad():
                    predictions.append(float(model(pair, state)[0][0, -1]))
            finally:
                hook.remove()
        numeric = (predictions[1] - predictions[0]) / (2 * epsilon)
        if np.isclose(numeric, magnitude, rtol=0.03, atol=2e-4):
            return float(target.detach()), cam.numpy(), {
                "analytic_directional_gradient": magnitude,
                "finite_difference_gradient": numeric,
                "finite_difference_epsilon": epsilon,
            }
    raise ValueError(f"Directional gradient check failed ({numeric:g} vs {magnitude:g})")


def save_figure(
    path: Path, name: str, frame: np.ndarray, cam: np.ndarray, scale: float, example: Example,
) -> None:
    """Render the second frame, aligned overlay and original feature grid."""
    cmap = LinearSegmentedColormap.from_list("signed", ("#205e80", "#f5f8fa", "#ff7900"))
    norm = TwoSlopeNorm(vmin=-scale, vcenter=0, vmax=scale)
    figure = Figure(figsize=(12, 4.5), layout="constrained")
    FigureCanvasAgg(figure)
    axes = figure.subplots(1, 3)
    title = name.replace("-", " ").capitalize()
    figure.suptitle(
        f"CNN-GRU signed Grad-CAM | {title}\n"
        f"Label {example.target_mps:.2f} m/s · Prediction {example.raw_mps:.2f} m/s · "
        f"Error {example.error:+.2f} m/s"
    )
    axes[0].imshow(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    axes[0].set_title("Second frame")
    grey = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255
    axes[1].imshow(0.6 * grey + 0.4, cmap="gray", vmin=0, vmax=1)
    enlarged = cv2.resize(cam, (frame.shape[1], frame.shape[0]), interpolation=cv2.INTER_LINEAR)
    axes[1].imshow(enlarged, cmap=cmap, norm=norm, alpha=0.86)
    axes[1].set_title("Signed attribution overlay")
    grid = axes[2].imshow(cam, cmap=cmap, norm=norm, interpolation="nearest")
    axes[2].set_title("4 × 10 feature grid")
    for axis in axes:
        axis.set_axis_off()
    figure.colorbar(grid, ax=axes.tolist(), orientation="horizontal", label="Signed attribution")
    with atomic_output(path) as stream:
        figure.savefig(stream, format="png", dpi=180)


def analyse(test_dir: Path, output_dir: Path, data_dir: Path | None = None) -> None:
    """Explain two saved raw predictions from the final held-out test."""
    settings = json.loads((test_dir / "settings.json").read_text(encoding="utf-8"))
    gru_settings = settings["configs"]["gru"]
    config = Config(**{**gru_settings, "model_args": tuple(gru_settings["model_args"].items())})
    data_dir = comma2k19_root(data_dir or Path(settings["data_dir"])).resolve()
    checkpoint = test_dir / "gru.pt"
    predictions = test_dir / "gru-predictions.csv"
    examples = select_examples(predictions, set(settings["test_clips"]), config.steps - 1)

    torch.set_num_threads(min(4, torch.get_num_threads()))
    model = FlowGRU(**dict(config.model_args))
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    model.eval()
    results = []
    for name, (example, count) in tqdm(examples.items(), desc="Computing signed Grad-CAM", unit="example"):
        video = (data_dir / example.clip).resolve()
        if not video.is_relative_to(data_dir):
            raise ValueError(f"Clip path is outside the dataset: {example.clip}")
        flow, state = replay_pair(model, video, example, config)
        prediction, cam, check = signed_grad_cam(model, flow, state)
        if not np.isclose(prediction, example.raw_mps, atol=1e-4, rtol=1e-5):
            raise ValueError(f"Replayed speed differs from the saved prediction in {example.clip}")
        frame = align_frame(read_frame(video, example.previous_frame + 1))
        if config.crop:
            frame = frame[slice(*CROP_ROWS)]
        details = {
            **asdict(example), "name": name, "candidate_count": count,
            "current_frame": example.previous_frame + 1, "signed_error_mps": example.error,
            "replayed_mps": prediction, "map_min": float(cam.min()), "map_max": float(cam.max()),
            "gradient_check": check,
        }
        results.append((name, example, cam, frame, details))

    scale = max(float(np.abs(cam).max()) for _, _, cam, _, _ in results)
    if scale <= 0:
        raise ValueError("Both signed attribution maps are zero")
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, example, cam, frame, _ in results:
        with atomic_output(output_dir / f"{name}-signed-map.npy") as stream:
            np.save(stream, cam)
        save_figure(output_dir / f"{name}-signed-grad-cam.png", name, frame, cam, scale, example)
    write_json(output_dir / "metadata.json", {
        "checkpoint_sha256": sha256(checkpoint.read_bytes()).hexdigest(),
        "layer": "encoder.features (final post-ReLU feature maps)",
        "target": "predicted speed in m/s for the current pair with GRU history fixed",
        "method": "sum of feature maps weighted by the spatial mean of their target gradients",
        "candidate_history_pairs": config.steps - 1,
        "candidate_pair_stride": PAIR_STRIDE,
        "selection": {
            "lower-error": "median absolute error among candidates with |error| <= 0.5 m/s and target >= 5 m/s",
            "underestimation": "median absolute error among candidates with signed error <= -5 m/s",
        },
        "shared_max_absolute_attribution": scale,
        "examples": [details for _, _, _, _, details in results],
    })
    tqdm.write(f"Wrote signed Grad-CAM results to {output_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test-dir", type=Path, default=TEST_DIR, help="Saved final-testing outputs")
    parser.add_argument("--data-dir", type=Path, help="Override the dataset path in the saved settings")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()
    analyse(args.test_dir, args.output_dir, args.data_dir)


if __name__ == "__main__":
    main()
