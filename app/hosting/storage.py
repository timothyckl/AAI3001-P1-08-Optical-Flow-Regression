"""Persistent video metadata and frame-pair results for Vercel Functions."""

from functools import cache
import hmac
import os
from uuid import UUID

from fastapi import HTTPException
from pydantic import BaseModel, Field
import psycopg
from psycopg.rows import dict_row

from .video import Prediction, Video


class UploadReceipt(BaseModel):
    id: UUID
    url: str = Field(max_length=16384)
    signature: str = Field(pattern=r"^[0-9a-f]{64}$")


def database_url() -> str:
    url = os.environ.get("DATABASE_URL") or os.environ.get("POSTGRES_URL")
    if not url:
        raise HTTPException(503, "Connect the Neon database to this deployment.")
    return url


def verify_receipt(receipt: UploadReceipt, kind: str) -> None:
    data = f"{kind}\n{receipt.id}\n{receipt.url}".encode()
    expected = hmac.digest(database_url().encode(), data, "sha256").hex()
    if not hmac.compare_digest(receipt.signature, expected):
        raise HTTPException(400, "Invalid upload receipt.")


@cache
def prepare_database(url: str) -> None:
    with psycopg.connect(url) as db:
        db.execute("SELECT pg_advisory_xact_lock(1078631)")
        db.execute("""
            CREATE TABLE IF NOT EXISTS dashcam_videos (
                id uuid PRIMARY KEY, url text NOT NULL, name text NOT NULL,
                fps double precision NOT NULL, frames integer NOT NULL,
                width integer NOT NULL, height integer NOT NULL, labels_url text,
                run_id uuid, model text, state text NOT NULL DEFAULT 'ready',
                stop boolean NOT NULL DEFAULT false,
                created timestamptz NOT NULL DEFAULT now(),
                updated timestamptz NOT NULL DEFAULT now()
            )
        """)
        db.execute("""
            CREATE TABLE IF NOT EXISTS dashcam_points (
                video_id uuid REFERENCES dashcam_videos(id) ON DELETE CASCADE,
                position integer NOT NULL, first_frame integer NOT NULL, second_frame integer NOT NULL,
                time double precision NOT NULL, speed double precision NOT NULL,
                PRIMARY KEY (video_id, position)
            )
        """)


def connect():
    url = database_url()
    prepare_database(url)
    return psycopg.connect(url, autocommit=True, row_factory=dict_row)


def get_video(db, video_id: UUID, *, lock: bool = False) -> dict:
    row = db.execute("""
        SELECT *, updated > now() - interval '310 seconds' AS recent
        FROM dashcam_videos WHERE id = %s AND created > now() - interval '1 day'
    """ + (" FOR UPDATE" if lock else ""), (video_id,)).fetchone()
    if row is None:
        raise HTTPException(404, "This upload has expired. Upload the video again.")
    return row


def video_from_row(row: dict) -> Video:
    return Video(row["url"], row["name"], row["fps"], row["frames"], row["width"], row["height"], "")


def prediction_from_row(row: dict) -> Prediction:
    return Prediction(row["first_frame"], row["second_frame"], row["time"], row["speed"])
