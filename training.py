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


