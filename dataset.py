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
    target_width, target_height = FRAME_SIZE
    if width * target_height > height * target_width:
        kept_width = height * target_width // target_height
        left = (width - kept_width) // 2
        frame = frame[:, left:left + kept_width]
    elif width * target_height < height * target_width:
        kept_height = width * target_height // target_width
        top = (height - kept_height) // 2
        frame = frame[top:top + kept_height]
    if (frame.shape[1], frame.shape[0]) != FRAME_SIZE:
        frame = cv2.resize(frame, FRAME_SIZE, interpolation=cv2.INTER_AREA)
    return frame


def prepare_frame(frame: np.ndarray, *, crop: bool = True) -> np.ndarray:
    """Apply the app's 4:3 greyscale preprocessing."""
    grey = cv2.cvtColor(align_frame(frame), cv2.COLOR_BGR2GRAY)
    road = grey[slice(*CROP_ROWS)] if crop else grey
    return cv2.resize(road, WORK_SIZE, interpolation=cv2.INTER_AREA)


def dense_flow(previous: np.ndarray, current: np.ndarray, window_size: int) -> np.ndarray:
    """Return raw (dx, dy) in working-image pixels per frame."""
    flow = cv2.calcOpticalFlowFarneback(
        previous, current, None,
        pyr_scale=0.5, levels=3, winsize=window_size, iterations=3,
