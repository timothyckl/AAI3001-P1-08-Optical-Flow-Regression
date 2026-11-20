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
        return Video(path, name, fps, int(count), width, height, frame_preview(frame))


def read_labels(contents: bytes, video: Video) -> np.ndarray:
    try:
        values = np.array([
            float(line) for line in contents.decode("utf-8-sig").splitlines() if line.strip()
        ], dtype=np.float64)
    except (ValueError, UnicodeError):
        raise ValueError("Labels need one speed in m/s per line, without a header.") from None
    if not len(values) or not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("Labels must be finite, non-negative speeds in m/s.")
    seconds = ceil(video.duration)
    if len(values) == video.frames:
        return values
    if len(values) == seconds:
        return np.interp(np.arange(video.frames) / video.fps, np.arange(seconds) + 0.5, values)
    raise ValueError(
        f"Expected {video.frames:,} frame labels or {seconds:,} second labels. "
        f"Received {len(values):,}."
    )


def frame_preview(frame: np.ndarray) -> str:
    """Show the same road region as the model input, in colour."""
    return image_url(align_frame(frame)[slice(*CROP_ROWS)], "jpeg")


def image_url(image: np.ndarray, kind: str) -> str:
    ok, encoded = cv2.imencode(f".{kind}", image)
    if not ok:
        raise ValueError("Could not encode the preview.")
    return f"data:image/{kind};base64,{b64encode(encoded).decode('ascii')}"


def flow_colour(flow: np.ndarray) -> np.ndarray:
    magnitude, angle = cv2.cartToPolar(*flow)
    hsv = np.empty((*magnitude.shape, 3), dtype=np.uint8)
    hsv[..., 0] = (angle * (90 / np.pi)) % 180
    hsv[..., 1] = 255
    hsv[..., 2] = np.clip(magnitude / FLOW_DISPLAY_MAX, 0, 1) * 255
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)


def flow_legend() -> bytes:
    y, x = np.mgrid[-1:1:64j, -1:1:64j]
    vectors = np.stack((x, y)).astype(np.float32) * FLOW_DISPLAY_MAX
    alpha = ((x**2 + y**2 <= 1) * 255).astype(np.uint8)
    return cv2.imencode(".png", np.dstack((flow_colour(vectors), alpha)))[1].tobytes()


def pair_flow(previous: np.ndarray, current: np.ndarray, window: int, interval: float) -> np.ndarray:
    flow = dense_flow(previous, current, window) / (TARGET_FPS * interval)
    # The supplied checkpoints were trained on float16 flow caches.
    return flow.astype(np.float16).astype(np.float32)


def predict_video(
    video: Video, model: Model, stopped: Event,
) -> Iterator[tuple[Prediction, np.ndarray, np.ndarray]]:
    """Infer every sampled pair, even when the client receives fewer previews."""
    predictor = Predictor(model)
    window = FLOW_WINDOWS[model]
    with open_video(video.path) as capture:
        previous = None
        previous_index, index, sample = 0, -1, 0
        while not stopped.is_set():
            ok, frame = capture.read()
            if not ok:
                if index < video.frames - 2:
                    raise ValueError("Decoding stopped early. Try re-encoding the video as MP4.")
                return
            index += 1
            # Use the closest source frame to each point on the 20 Hz grid.
            if index < floor(sample * video.fps / TARGET_FPS + 0.5):
                continue
            sample += 1
            current = prepare_frame(frame)
            if previous is not None:
                interval = (index - previous_index) / video.fps
                flow = pair_flow(previous, current, window, interval)
                speed = predictor.predict(flow)
                if not isfinite(speed):
                    raise ValueError("The model produced an invalid speed for this video.")
                yield Prediction(previous_index, index, index / video.fps, speed), frame, flow
            previous, previous_index = current, index


def preview_pair(frame: np.ndarray, flow: np.ndarray) -> dict[str, str]:
    return {"frame": frame_preview(frame), "flow": image_url(flow_colour(flow), "png")}


def review_pair(video: Video, prediction: Prediction, model: Model) -> dict[str, str]:
    """Recreate the selected pair's visuals without rerunning its model."""
    with open_video(video.path) as capture:
        capture.set(cv2.CAP_PROP_POS_FRAMES, prediction.first)
        ok, first = capture.read()
        if not ok:
            raise ValueError("The selected frame pair could not be decoded.")
        for _ in range(prediction.second - prediction.first):
            ok, second = capture.read()
            if not ok:
                raise ValueError("The selected frame pair could not be decoded.")
    flow = pair_flow(
        prepare_frame(first), prepare_frame(second), FLOW_WINDOWS[model],
        (prediction.second - prediction.first) / video.fps,
    )
    return preview_pair(second, flow)
