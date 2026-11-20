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


@app.put("/api/videos/{video_id}/labels")
def register_labels(video_id: UUID, receipt: UploadReceipt):
    verify_receipt(receipt, "labels")
    with connect() as db:
        row = get_video(db, video_id)
        try:
            labels = labels_for(receipt.url, video_from_row(row))
        except ValueError as error:
            raise HTTPException(422, str(error)) from error
        with db.transaction():
            row = get_video(db, video_id, lock=True)
            if row["state"] == "running" and row["recent"]:
                raise HTTPException(409, "Stop the current run before changing labels.")
            db.execute("UPDATE dashcam_videos SET labels_url = %s WHERE id = %s", (receipt.url, video_id))
            points = [
                prediction_from_row(point).point(labels) for point in db.execute(
                    "SELECT * FROM dashcam_points WHERE video_id = %s ORDER BY position", (video_id,),
                )
            ]
    return StreamingResponse(json.JSONEncoder().iterencode({"points": points}), media_type="application/json")


def stream_run(row: dict, run_id: UUID, model: Model) -> Iterator[str]:
    video = video_from_row(row)
    video_id = row["id"]
    stopped = Event()
    frames = predict_video(video, model, stopped)
    started = sent = monotonic()
    saved = 0
    pending = []
    status = "error"
    terminal = {"type": "error", "message": "Inference failed. Try the video again."}
    try:
        labels = labels_for(row["labels_url"], video)
        with connect() as db:
            def snapshots():
                nonlocal saved
                with db.transaction(), db.cursor() as cursor:
                    cursor.executemany("""
                        INSERT INTO dashcam_points VALUES (%s, %s, %s, %s, %s, %s)
                    """, [
                        (video_id, i, point.first, point.second, point.time, point.speed)
                        for i, point in enumerate(pending, start=saved)
                    ])
                    state = cursor.execute("""
                        UPDATE dashcam_videos SET updated = now()
                        WHERE id = %s AND run_id = %s RETURNING stop
                    """, (video_id, run_id)).fetchone()
                    if state is None:
                        raise ValueError("This run is no longer active.")
                if state["stop"]:
                    stopped.set()
                saved += len(pending)
                payload = {
                    "type": "snapshot", "points": [point.point(labels) for point in pending],
                    "progress": min(pending[-1].time / video.duration, 0.999),
                    **preview_pair(frame, flow),
                }
                pending.clear()
                return json.dumps(payload, separators=(",", ":")) + "\n"

            timed_out = False
            for prediction, frame, flow in frames:
                pending.append(prediction)
                now = monotonic()
                if not saved or now - sent >= UPDATE_INTERVAL:
                    yield snapshots()
                    sent = now
                if now - started >= RUN_BUDGET:
                    timed_out = True
                    stopped.set()
            if pending:
                yield snapshots()
            if timed_out:
                status = "stopped"
                terminal = {"type": "error", "message": "This run reached the hosting time limit. Its processed frames are available to review."}
            elif saved or stopped.is_set():
                status = "stopped" if stopped.is_set() else "complete"
                terminal = {"type": status}
            else:
                raise ValueError("The video does not contain a usable frame pair.")
    except ValueError as error:
        terminal["message"] = str(error)
    except Exception as error:
        logging.error("Hosted inference failed (%s)", type(error).__name__)
    finally:
        frames.close()
        with connect() as db:
            db.execute("""
                UPDATE dashcam_videos SET state = %s, updated = now()
                WHERE id = %s AND run_id = %s
            """, (status, video_id, run_id))
    yield json.dumps(terminal) + "\n"


@app.post("/api/videos/{video_id}/run")
def run_video(video_id: UUID, model: Model):
    run_id = uuid4()
    with connect() as db, db.transaction():
        row = get_video(db, video_id, lock=True)
        if row["state"] == "running" and row["recent"]:
            raise HTTPException(409, "Another run is active for this video.")
        db.execute("DELETE FROM dashcam_points WHERE video_id = %s", (video_id,))
        db.execute("""
            UPDATE dashcam_videos SET run_id = %s, model = %s, state = 'running', stop = false, updated = now()
            WHERE id = %s
        """, (run_id, model, video_id))
    return StreamingResponse(stream_run(row, run_id, model), media_type="application/x-ndjson",
                             headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"})


@app.post("/api/videos/{video_id}/stop", status_code=204)
def stop_video(video_id: UUID):
    with connect() as db:
        get_video(db, video_id)
        db.execute("UPDATE dashcam_videos SET stop = true WHERE id = %s AND state = 'running'", (video_id,))
    return Response(status_code=204)


@app.get("/api/videos/{video_id}/review/{index}")
def review_video(video_id: UUID, index: int):
    with connect() as db:
        row = get_video(db, video_id)
        if row["state"] == "running" and row["recent"]:
            raise HTTPException(409, "Review is available after the run stops.")
        point = db.execute(
            "SELECT * FROM dashcam_points WHERE video_id = %s AND position = %s", (video_id, index),
        ).fetchone()
    if point is None:
        raise HTTPException(404, "This frame pair has no prediction.")
    try:
        return review_pair(video_from_row(row), prediction_from_row(point), row["model"])
    except ValueError as error:
        raise HTTPException(422, str(error)) from error


@app.get("/api/flow-legend")
def legend():
    return Response(flow_legend(), media_type="image/png", headers={"Cache-Control": "max-age=86400"})
