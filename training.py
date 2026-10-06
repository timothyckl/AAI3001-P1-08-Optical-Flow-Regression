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
