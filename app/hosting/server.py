"""Stream ONNX predictions on Vercel and persist review data in Postgres."""

from collections.abc import Iterator
import json
import logging
import os
from threading import Event
from time import monotonic
from uuid import UUID, uuid4

import certifi
import cv2
import httpx
from fastapi import FastAPI, HTTPException, Query, Response
from fastapi.responses import StreamingResponse

from .inference import Model
from .storage import (
    UploadReceipt, connect, get_video, prediction_from_row, verify_receipt, video_from_row,
)
from .video import flow_legend, inspect_video, predict_video, preview_pair, read_labels, review_pair


app = FastAPI()
cv2.setNumThreads(1)
# FFmpeg's bundled TLS library needs a CA file for private Blob HTTPS reads.
os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", f"ca_file;{certifi.where()}|tls_verify;1")
UPDATE_INTERVAL = 0.5
LABEL_LIMIT = 20 * 1024**2
# Leave time to flush the final batch before the Hobby Function limit.
RUN_BUDGET = 280


@app.get("/api/health")
def health():
    with connect() as db:
        db.execute("SELECT 1")
    return {"status": "ready", "runtime": "onnx"}


@app.post("/api/videos")
def register_video(receipt: UploadReceipt, name: str = Query(min_length=1, max_length=255)):
    verify_receipt(receipt, "video")
    try:
        video = inspect_video(receipt.url, name)
    except ValueError as error:
        raise HTTPException(422, str(error)) from error
    with connect() as db:
        db.execute("DELETE FROM dashcam_videos WHERE created < now() - interval '1 day'")
        db.execute("""
            INSERT INTO dashcam_videos (id, url, name, fps, frames, width, height)
            VALUES (%s, %s, %s, %s, %s, %s, %s) ON CONFLICT (id) DO NOTHING
        """, (receipt.id, receipt.url, video.name, video.fps, video.frames, video.width, video.height))
    return {
        "id": receipt.id, "name": video.name, "fps": video.fps, "duration": video.duration,
        "width": video.width, "height": video.height, "frame": video.preview,
    }


def labels_for(url, video):
    if not url:
        return None
    with httpx.stream("GET", url, timeout=20) as response:
        response.raise_for_status()
        contents = bytearray()
        for chunk in response.iter_bytes():
            contents.extend(chunk)
            if len(contents) > LABEL_LIMIT:
                raise ValueError("Choose a labels file no larger than 20 MB.")
    return read_labels(bytes(contents), video)

