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
                raise HTTPException(422, str(error)) from error
            raise
        app.state.uploads[video_id] = Upload(video)
    return {
        "id": video_id, "name": video.name, "fps": video.fps, "duration": video.duration,
        "width": video.width, "height": video.height, "frame": video.preview,
    }


@app.put("/api/videos/{video_id}/labels")
async def upload_labels(request: Request, video_id: UUID) -> dict:
    upload = get_upload(video_id)
    if upload.run is not None and upload.run is app.state.active_run:
        raise HTTPException(409, "Stop the current run before changing labels.")
    contents = bytearray()
    async for chunk in upload_chunks(request, MAX_LABEL_BYTES, "labels"):
        contents.extend(chunk)
    try:
        labels = await run_in_threadpool(read_labels, bytes(contents), upload.video)
    except ValueError as error:
        raise HTTPException(422, str(error)) from error
    if upload.run is not None and upload.run is app.state.active_run:
        raise HTTPException(409, "Stop the current run before changing labels.")
    upload.labels = labels
    predictions = upload.run.predictions if upload.run is not None else []
    return {"points": [prediction.point(labels) for prediction in predictions]}


def preview_updates(video: Video, run: Run) -> Iterator[tuple[list[Prediction], dict[str, str]]]:
    """Send batches of scalar results with one aligned preview per batch."""
    frames = predict_video(video, run.model, run.stopped)
    pending = []
    sent = monotonic()
    try:
        for prediction, frame, flow in frames:
            pending.append(prediction)
            if not run.predictions or monotonic() - sent >= UPDATE_INTERVAL:
                yield pending, preview_pair(frame, flow)
                pending = []
                sent = monotonic()
        if pending:
            yield pending, preview_pair(frame, flow)
    finally:
        frames.close()


async def stream_run(upload: Upload, run: Run) -> AsyncIterator[str]:
    updates = preview_updates(upload.video, run)
    try:
        while update := await run_in_threadpool(next, updates, None):
            predictions, previews = update
            run.predictions.extend(predictions)
            time = predictions[-1].time
            yield json.dumps({
                "type": "snapshot", "points": [p.point(upload.labels) for p in predictions],
                "progress": min(time / upload.video.duration, 0.999), **previews,
            }) + "\n"
        if not run.predictions and not run.stopped.is_set():
            raise ValueError("The video does not contain a usable frame pair.")
        final = {"type": "stopped" if run.stopped.is_set() else "complete"}
    except ValueError as error:
        final = {"type": "error", "message": str(error)}
    except Exception:
        logging.exception("Video inference failed")
        final = {"type": "error", "message": "Inference failed. Check that the model weights are available."}
    finally:
        with CancelScope(shield=True):
            run.stopped.set()
            await run_in_threadpool(updates.close)
            upload.last_used = monotonic()
            app.state.active_run = None
    yield json.dumps(final) + "\n"


@app.post("/api/videos/{video_id}/run")
async def run_video(video_id: UUID, model: Model) -> StreamingResponse:
    upload = get_upload(video_id)
    if app.state.active_run is not None:
        raise HTTPException(409, "Another run is active. Try again after it finishes.")
    run = Run(model)
    upload.run = app.state.active_run = run
    return StreamingResponse(
        stream_run(upload, run), media_type="application/x-ndjson",
        headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"},
    )


@app.post("/api/videos/{video_id}/stop", status_code=204)
async def stop_video(video_id: UUID) -> Response:
    upload = get_upload(video_id)
    if upload.run is not None and upload.run is app.state.active_run:
        upload.run.stopped.set()
    return Response(status_code=204)


@app.get("/api/videos/{video_id}/review/{index}")
async def review_video(video_id: UUID, index: int) -> dict[str, str]:
    upload = get_upload(video_id)
    run = upload.run
    if run is None or run is app.state.active_run:
        raise HTTPException(409, "Review is available after the run stops.")
    if not 0 <= index < len(run.predictions):
        raise HTTPException(404, "This frame pair has no prediction.")
    try:
        return await run_in_threadpool(review_pair, upload.video, run.predictions[index], run.model)
    except ValueError as error:
        raise HTTPException(422, str(error)) from error


@app.get("/api/flow-legend")
def legend() -> Response:
    return Response(flow_legend(), media_type="image/png", headers={"Cache-Control": "max-age=86400"})


if DIST.is_dir():
    app.mount("/", StaticFiles(directory=DIST, html=True), name="dashboard")
