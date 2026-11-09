"""Decode uploaded videos and compute optical flow on demand."""

from base64 import b64encode
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from math import ceil, floor, isfinite
from pathlib import Path
from threading import Event

import cv2
import numpy as np

from dataset import CROP_ROWS, align_frame, dense_flow, prepare_frame

from .inference import FLOW_WINDOWS, Model, Predictor


TARGET_FPS = 20
FLOW_DISPLAY_MAX = 8.0


@dataclass(frozen=True)
class Video:
    path: Path | str
    name: str
    fps: float
    frames: int
    width: int
    height: int
    preview: str

    @property
    def duration(self) -> float:
        return (self.frames - 1) / self.fps

