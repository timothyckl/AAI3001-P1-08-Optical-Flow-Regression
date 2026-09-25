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
        poly_n=5, poly_sigma=1.2, flags=0,
    )
    flow = cv2.resize(flow, FLOW_SIZE, interpolation=cv2.INTER_AREA)
    return np.ascontiguousarray(flow.transpose(2, 0, 1), dtype=np.float32)


def frame_labels(segment: Path) -> tuple[np.ndarray, np.ndarray]:
    """Interpolate CAN speed in m/s onto the camera timestamps."""
    frame_times = np.load(segment / "global_pose/frame_times", allow_pickle=False)
    can_times = np.load(segment / "processed_log/CAN/speed/t", allow_pickle=False)
    can_speeds = np.load(segment / "processed_log/CAN/speed/value", allow_pickle=False)
    if (
        frame_times.ndim != 1 or len(frame_times) < 2
        or can_times.ndim != 1 or can_speeds.shape != (len(can_times), 1)
        or not all(np.isfinite(a).all() for a in (frame_times, can_times, can_speeds))
        or np.any(np.diff(frame_times) <= 0) or np.any(np.diff(can_times) < 0)
    ):
        raise ValueError(f"Invalid camera or CAN metadata in {segment}")

    # Average repeat readings at the same CAN timestamp before interpolating.
    times, inverse, counts = np.unique(can_times, return_inverse=True, return_counts=True)
    if len(times) < 2:
        raise ValueError(f"Too few distinct CAN timestamps in {segment}")
    speeds = np.bincount(inverse, weights=can_speeds[:, 0]) / counts
    return frame_times, np.interp(frame_times, times, speeds, left=np.nan, right=np.nan)


def pair_labels(segment: Path, *, steps: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """Return pair targets and a mask that keeps only complete windows."""
    times, speeds = frame_labels(segment)
    intervals = np.diff(times)
    covered = np.isfinite(speeds)
    valid_pairs = (intervals <= MAX_FRAME_INTERVAL) & covered[:-1] & covered[1:]
    if steps > 1:
        boundaries = np.flatnonzero(np.diff(valid_pairs, prepend=False, append=False))
        for start, stop in zip(boundaries[::2], boundaries[1::2]):
            remainder = (stop - start) % steps
            valid_pairs[stop - remainder:stop] = False
    return (speeds[:-1] + speeds[1:]) / 2, valid_pairs


def load_targets(videos: list[Path], split: str, *, steps: int = 1) -> torch.Tensor:
    """Read usable speed targets from clip metadata."""
    targets = []
    for video in tqdm(videos, desc=f"Reading {split} speed labels", unit="clip"):
        speeds, valid_pairs = pair_labels(video.parent, steps=steps)
        targets.append(speeds[valid_pairs])
    if not any(batch.size for batch in targets):
        raise ValueError(f"No usable speed targets for {split}")
    return torch.from_numpy(np.concatenate(targets).astype(np.float32, copy=False))


def read_frame(video: Path, index: int) -> np.ndarray:
    """Read a frame by its sequential index, including for raw HEVC clips."""
    if index < 0:
        raise ValueError("Frame index must be non-negative")
    capture = cv2.VideoCapture(str(video))
    try:
        if not capture.isOpened():
            raise OSError(f"Cannot open {video}")
        for _ in range(index):
            if not capture.grab():
                raise OSError(f"Cannot decode frame {index} in {video}")
        ok, frame = capture.read()
        if not ok:
            raise OSError(f"Cannot decode frame {index} in {video}")
        return frame
    finally:
        capture.release()


def clip_samples(
    video: Path, steps: int, flow_window: int, *, crop: bool = True,
) -> Generator[Sample, None, None]:
    """Decode a clip sequentially and yield complete, non-overlapping samples."""
    speeds, valid_pairs = pair_labels(video.parent, steps=steps)
    capture = cv2.VideoCapture(str(video))
    flows, targets = [], []
    try:
        if not capture.isOpened():
            raise OSError(f"Cannot open {video}")
        ok, frame = capture.read()
        if not ok:
            raise OSError(f"Cannot decode frame 0 in {video}")
        previous = prepare_frame(frame, crop=crop)

        for index, valid in enumerate(valid_pairs, start=1):
            ok, frame = capture.read()
            if not ok:
                raise OSError(f"Cannot decode frame {index} in {video}")
            current = prepare_frame(frame, crop=crop)
            if valid:
                flow = dense_flow(previous, current, flow_window)
                target = speeds[index - 1]
                if steps == 1:
                    yield torch.from_numpy(flow), torch.tensor(target, dtype=torch.float32)
                else:
                    flows.append(flow)
                    targets.append(target)
                    if len(flows) == steps:
                        sample = (
                            torch.from_numpy(np.stack(flows)),
                            torch.tensor(targets, dtype=torch.float32),
                        )
                        flows.clear()
                        targets.clear()
                        yield sample
            else:
                flows.clear()
                targets.clear()
            previous = current

        if capture.grab():
            raise ValueError(f"More video frames than camera timestamps in {video}")
    finally:
        capture.release()


class DashcamDataset(IterableDataset[Sample]):
    """Stream frame pairs in clip order, with each clip assigned to one worker."""

    def __init__(
        self, videos: Iterable[Path], *, steps: int = 1, flow_window: int = 15,
        crop: bool = True, training: bool = False, seed: int = 0,
    ) -> None:
        if steps < 1 or flow_window < 1:
            raise ValueError("Sequence length and flow window must be positive")
        self.videos = sorted(videos)
        self.steps = steps
        self.flow_window = flow_window
        self.crop = crop
        self.training = training
        self.seed = seed
        self.epoch = 0

    def clips_for_epoch(self, epoch: int) -> list[Path]:
        """Return the clip order used for iteration and batch counting."""
        videos = self.videos.copy()
        if self.training:
            Random(self.seed + epoch).shuffle(videos)
        return videos

    def __iter__(self) -> Iterator[Sample]:
        videos = self.clips_for_epoch(self.epoch)
        worker = get_worker_info()
        if worker is not None:
            videos = videos[worker.id::worker.num_workers]

        for video in videos:
            yield from clip_samples(video, self.steps, self.flow_window, crop=self.crop)


def configure_worker(_worker_id: int) -> None:
    cv2.setNumThreads(1)


def make_batch_loader(
    dataset: DashcamDataset, batch_size: int, workers: int, device: torch.device,
) -> DataLoader[Sample]:
    """Prefetch one batch per worker and pin batches for CUDA transfers."""
    return DataLoader(
        dataset,
        batch_size=batch_size,
        num_workers=workers,
        worker_init_fn=configure_worker,
        prefetch_factor=1 if workers else None,
        pin_memory=device.type == "cuda",
        # New worker copies pick up the clip order for each epoch.
        persistent_workers=False,
    )


def comma2k19_root(data_dir: Path) -> Path:
    """Find the chunk root when given either the data directory or the dataset itself."""
    nested = data_dir / "comma2k19"
    return nested if any(nested.glob(VIDEO_GLOB)) else data_dir


def make_loaders(
    data_dir: Path = DATA_DIR, *, held_out_routes: Iterable[str] | None = None,
    steps: int = 1, flow_window: int = 15, workers: int = 2, seed: int = 0,
) -> tuple[DataLoader[Sample], DataLoader[Sample]]:
    """Build training and test loaders with disjoint routes."""
    videos = sorted(comma2k19_root(data_dir).glob(VIDEO_GLOB))
    routes = {video.parent.parent.name for video in videos}
    if len(routes) < 2:
        raise ValueError(f"Expected at least two routes in {data_dir}")

    if held_out_routes is None:
        ordered_routes = sorted(routes)
        Random(seed).shuffle(ordered_routes)
        test_routes = set(ordered_routes[:max(1, round(len(routes) * 0.2))])
    else:
        test_routes = set(held_out_routes)
        if not test_routes or test_routes >= routes or test_routes - routes:
            raise ValueError("Held-out routes must be a non-empty proper subset of available routes")

    training_videos = [v for v in videos if v.parent.parent.name not in test_routes]
    test_videos = [v for v in videos if v.parent.parent.name in test_routes]
    dataset_options = dict(steps=steps, flow_window=flow_window, seed=seed)
    train_dataset = DashcamDataset(training_videos, training=True, **dataset_options)
    test_dataset = DashcamDataset(test_videos, **dataset_options)
    loader_options = dict(
        batch_size=64 if steps == 1 else 16,
        num_workers=workers,
        worker_init_fn=configure_worker,
    )
    train_loader = DataLoader(train_dataset, **loader_options)
    test_loader = DataLoader(test_dataset, **loader_options)
    return train_loader, test_loader
