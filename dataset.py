"""Stream labelled dashcam optical flow into PyTorch batches."""

from collections.abc import Generator, Iterable, Iterator
from pathlib import Path
from random import Random

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, IterableDataset, get_worker_info
from tqdm import tqdm


FRAME_SIZE = (640, 480)
CROP_ROWS = (104, 360)
WORK_SIZE = (320, 128)
FLOW_SIZE = (160, 64)
MAX_FRAME_INTERVAL = 0.075
DATA_DIR = Path(__file__).resolve().parent / "data"
VIDEO_GLOB = "Chunk_*/*/*/video.hevc"

Sample = tuple[torch.Tensor, torch.Tensor]


def align_frame(frame: np.ndarray) -> np.ndarray:
    """Centre-crop and resize a camera frame to the reference 4:3 geometry."""
    height, width = frame.shape[:2]
