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
