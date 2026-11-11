"""Serve the dashboard and stream predictions for temporary video uploads."""

from asyncio import Lock
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
import json
import logging
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from time import monotonic
from uuid import UUID, uuid4

import cv2
import numpy as np
import torch
from anyio import CancelScope
from fastapi import FastAPI, HTTPException, Query, Request, Response
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles

from .inference import Model
from .video import (
    Prediction, Video, flow_legend, inspect_video, predict_video, preview_pair,
    read_labels, review_pair,
)


MAX_VIDEO_BYTES = 500 * 1024**2
MAX_LABEL_BYTES = 20 * 1024**2
MAX_UPLOADS = 8
UPLOAD_TTL = 3600
UPDATE_INTERVAL = 0.25
DIST = Path(__file__).resolve().parent / "dist"


@dataclass
class Run:
    model: Model
    predictions: list[Prediction] = field(default_factory=list)
    stopped: Event = field(default_factory=Event)


@dataclass
class Upload:
    video: Video
    labels: np.ndarray | None = None
    run: Run | None = None
    last_used: float = field(default_factory=monotonic)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    cv2.setNumThreads(1)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    with TemporaryDirectory(prefix="dashcam-demo-") as directory:
        app.state.directory = Path(directory)
        app.state.uploads = {}
        app.state.upload_lock = Lock()
        app.state.active_run = None
        yield


app = FastAPI(lifespan=lifespan)


def get_upload(video_id: UUID) -> Upload:
    upload = app.state.uploads.get(video_id)
    if upload is None:
        raise HTTPException(404, "This upload has expired. Upload the video again.")
    upload.last_used = monotonic()
    return upload


def reserve_upload() -> None:
    # Protect a running job while reclaiming expired uploads and bounding disk use.
    uploads = app.state.uploads
    idle = sorted(
        (key for key, upload in uploads.items()
         if upload.run is None or upload.run is not app.state.active_run),
        key=lambda key: uploads[key].last_used,
    )
    now = monotonic()
    for key in idle:
        if len(uploads) < MAX_UPLOADS and now - uploads[key].last_used < UPLOAD_TTL:
            break
        uploads[key].video.path.unlink(missing_ok=True)
        del uploads[key]


async def upload_chunks(request: Request, limit: int, kind: str) -> AsyncIterator[bytes]:
    size = 0
    async for chunk in request.stream():
        size += len(chunk)
        if size > limit:
            raise HTTPException(413, f"Choose a {kind} file no larger than {limit // 1024**2} MB.")
        yield chunk


@app.post("/api/videos")
async def upload_video(request: Request, name: str = Query(min_length=1, max_length=255)) -> dict:
    async with app.state.upload_lock:
        reserve_upload()
        video_id = uuid4()
        suffix = Path(name).suffix.lower()
        suffix = suffix if suffix[1:].isalnum() and len(suffix) <= 10 else ".mp4"
        path = app.state.directory / f"{video_id}{suffix}"
        try:
            with path.open("wb") as output:
                async for chunk in upload_chunks(request, MAX_VIDEO_BYTES, "video"):
                    output.write(chunk)
            video = await run_in_threadpool(inspect_video, path, name)
        except BaseException as error:
            path.unlink(missing_ok=True)
            if isinstance(error, ValueError):
