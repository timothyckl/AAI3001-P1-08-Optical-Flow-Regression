"""Train and evaluate dashcam speed regressors."""

from collections.abc import Callable, Iterator
from contextlib import contextmanager
import json
import math
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter
from typing import BinaryIO

import cv2
import torch
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from config import cnn_config
from dataset import DashcamDataset, Sample, pair_labels
from models import Baseline, FlowCNN, FlowGRU
from models.flowcnn import SPEED_STD


VALIDATION_STEPS = 40
VALIDATION_BATCH_SIZE = 16
Model = Baseline | nn.Module


@contextmanager
def atomic_output(path: Path) -> Iterator[BinaryIO]:
    """Publish a completed experiment file in one rename."""
    with NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as output:
        temporary = Path(output.name)
        try:
            yield output
            output.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def write_json(path: Path, contents: dict[str, object]) -> None:
    payload = json.dumps(contents, indent=2, allow_nan=False)
    with atomic_output(path) as output:
        output.write((payload + "\n").encode("utf-8"))


def prepare_output(output_dir: Path, filename: str, manifest: dict[str, object]) -> None:
    """Create a run manifest or verify the settings before reusing saved work."""
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / filename
    if path.exists():
        if json.loads(path.read_text(encoding="utf-8")) != manifest:
            raise ValueError(f"The saved splits or settings differ in {output_dir}")
    else:
        if any(output_dir.iterdir()):
            raise ValueError(f"Expected an empty output directory: {output_dir}")
        write_json(path, manifest)


def select_device() -> torch.device:
    """Select the available device and configure CPU preprocessing."""
    cv2.setNumThreads(1)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    torch.set_num_threads(min(4, torch.get_num_threads()))
    return torch.device("cpu")


def augment(flows: torch.Tensor, targets: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Flip and scale each sample consistently across its frames, then add flow noise."""
    device = flows.device
    flow_shape = (len(flows),) + (1,) * (flows.ndim - 1)
    target_shape = (len(targets),) + (1,) * (targets.ndim - 1)
    mirror = torch.rand(len(flows), device=device) < 0.5
    mirror = mirror.reshape(flow_shape)
    flows = torch.where(mirror, flows.flip(-1), flows)
    dx = torch.where(mirror, -flows[..., :1, :, :], flows[..., :1, :, :])
    flows = torch.cat((dx, flows[..., 1:, :, :]), dim=-3)
    scale = torch.exp((2 * torch.rand(len(flows), device=device) - 1) * math.log(1.3))
    flows = flows * scale.reshape(flow_shape) + 0.05 * torch.randn_like(flows)
    return flows, targets * scale.reshape(target_shape)


def predict_speeds(model: Model, flows: torch.Tensor) -> torch.Tensor:
    """Align the models' predictions with the batch and time axes of their targets."""
    if isinstance(model, FlowGRU):
        speeds, _ = model(flows)
        return speeds
    if isinstance(model, FlowCNN) and flows.ndim == 5:
        return model(flows.flatten(0, 1)).reshape(flows.shape[:2])
    return model(flows)


def optimiser_steps(dataset: DashcamDataset, batch_size: int, workers: int, epochs: int) -> int:
    """Count batches including the last partial batch from each worker."""
    samples = {
        video: int(pair_labels(video.parent, steps=dataset.steps)[1].sum()) // dataset.steps
        for video in dataset.videos
    }
    worker_count = max(1, workers)
    total = 0
    for epoch in range(epochs):
        clips = dataset.clips_for_epoch(epoch)
        for worker in range(worker_count):
            count = sum(samples[video] for video in clips[worker::worker_count])
            total += math.ceil(count / batch_size)
    return total


def train_model(
    name: str, model: nn.Module, loader: DataLoader[Sample], total: int,
    steps: int, device: torch.device, *, epochs: int = 1,
    on_epoch_end: Callable[[int], None] | None = None,
    learning_rate: float = cnn_config.learning_rate, weight_decay: float = cnn_config.weight_decay,
    augmentation: bool = True,
) -> float:
    """Train for the requested epochs and report throughput excluding callbacks."""
    batch_size = loader.batch_size
    if batch_size is None:
        raise ValueError("The training loader must batch frame pairs")
    if epochs < 1:
        raise ValueError("epochs must be at least 1")
    optimiser = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    if loader.num_workers and isinstance(loader.dataset, DashcamDataset):
        total_steps = optimiser_steps(loader.dataset, batch_size, loader.num_workers, epochs)
    else:
        total_steps = epochs * math.ceil(total / (batch_size * steps))
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimiser, max_lr=learning_rate, total_steps=total_steps,
    )
    non_blocking = loader.pin_memory and device.type == "cuda"
    elapsed = 0.0
    for epoch in range(epochs):
        start = perf_counter()
        model.train()
        if isinstance(loader.dataset, DashcamDataset):
            loader.dataset.epoch = epoch
        seen = 0
        with tqdm(
            total=total, desc=f"{name} training {epoch + 1}/{epochs}",
            unit="pair", dynamic_ncols=True,
        ) as progress:
            for flows, targets in loader:
                flows = flows.to(device, non_blocking=non_blocking)
                targets = targets.to(device, non_blocking=non_blocking)
                if augmentation:
                    flows, targets = augment(flows, targets)
                optimiser.zero_grad(set_to_none=True)
                predictions = predict_speeds(model, flows)
                if predictions.shape != targets.shape:
                    raise ValueError(f"{name} prediction and target shapes differ")
                loss = ((predictions - targets) / SPEED_STD).square().mean()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                optimiser.step()
                scheduler.step()
                seen += targets.numel()
                progress.update(targets.numel())
        if seen != total:
            raise ValueError(f"Expected {total} training pairs in epoch {epoch + 1}, got {seen}")
        elapsed += perf_counter() - start
        if on_epoch_end is not None:
            on_epoch_end(epoch + 1)
    return epochs * total / elapsed


@torch.inference_mode()
def evaluate(
    models: dict[str, Model], loader: DataLoader[Sample], total: int, device: torch.device,
    *, desc: str = "Validating all four models",
) -> tuple[dict[str, dict[str, float]], float]:
    """Score every model on the same frame pairs and report validation throughput."""
    for model in models.values():
        if isinstance(model, nn.Module):
            model.eval()
    absolute_error = torch.zeros(len(models), dtype=torch.float64)
    squared_error = torch.zeros_like(absolute_error)
    seen = 0
    start = perf_counter()
    non_blocking = loader.pin_memory and device.type == "cuda"
    with tqdm(total=total, desc=desc, unit="pair", dynamic_ncols=True) as progress:
        for flows, targets in loader:
            flows = flows.to(device, non_blocking=non_blocking)
            predictions = torch.stack([predict_speeds(model, flows) for model in models.values()])
            if predictions.shape[1:] != targets.shape:
                raise ValueError("Validation prediction and target shapes differ")
            errors = (predictions.cpu().double() - targets).flatten(1)
            absolute_error += errors.abs().sum(dim=1)
            squared_error += errors.square().sum(dim=1)
            seen += targets.numel()
            progress.update(targets.numel())
    if seen != total:
        raise ValueError(f"Expected {total} validation pairs, got {seen}")

    metrics = {
        name: {
            "mae_mps": absolute_error[index].item() / seen,
            "mse_mps2": squared_error[index].item() / seen,
        }
        for index, name in enumerate(models)
    }
    return metrics, seen / (perf_counter() - start)
