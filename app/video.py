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


@dataclass(frozen=True)
class Prediction:
    first: int
    second: int
    time: float
    speed: float

    def point(self, labels: np.ndarray | None) -> dict[str, float | None]:
        truth = None if labels is None else float(labels[self.first] / 2 + labels[self.second] / 2)
        return {"time": self.time, "speed": self.speed, "truth": truth}


@contextmanager
def open_video(path: Path | str) -> Iterator[cv2.VideoCapture]:
    capture = cv2.VideoCapture(str(path))
    try:
        if not capture.isOpened():
            raise ValueError("This video could not be opened. Try an MP4 file.")
        yield capture
    finally:
        capture.release()


def inspect_video(path: Path | str, name: str) -> Video:
    with open_video(path) as capture:
        fps = capture.get(cv2.CAP_PROP_FPS)
        count = capture.get(cv2.CAP_PROP_FRAME_COUNT)
        if not isfinite(fps) or fps < 19.9:
            raise ValueError("Use a video with a frame rate of at least 20 fps.")
        if not isfinite(count) or count <= floor(fps / TARGET_FPS + 0.5):
            raise ValueError("The video is too short to form a frame pair at 20 fps.")
        ok, frame = capture.read()
        if not ok:
            raise ValueError("The first frame could not be decoded.")
        height, width = frame.shape[:2]
