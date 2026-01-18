import os
import time
import uuid
from typing import Optional, Tuple, Dict, Any, List

import redis

from backend.storage import upsert_job


REDIS_URL = os.environ.get("REDIS_URL", "redis://localhost:6379/0")

QUEUE_KEY = "anpr:queue"
JOB_META_KEY = "anpr:jobmeta"
JOB_IMAGE_PREFIX = "anpr:image:"
CONSUMER_ENABLED_KEY = "anpr:consumer_enabled"


def get_redis() -> redis.Redis:
    return redis.Redis.from_url(REDIS_URL, decode_responses=False)


def set_consumer_enabled(enabled: bool) -> None:
    r = get_redis()
    r.set(CONSUMER_ENABLED_KEY, b"1" if enabled else b"0")


def is_consumer_enabled() -> bool:
    r = get_redis()
    v = r.get(CONSUMER_ENABLED_KEY)
    return v == b"1"


def enqueue_image(filename: str, image_bytes: bytes) -> str:
    r = get_redis()
    job_id = str(uuid.uuid4())
    now = time.time()

    r.set(JOB_IMAGE_PREFIX + job_id, image_bytes)
    r.hset(JOB_META_KEY, job_id, filename.encode("utf-8"))
    r.rpush(QUEUE_KEY, job_id.encode("utf-8"))

    upsert_job(job_id=job_id, filename=filename, status="queued", created_at=now)

    return job_id


def queue_length() -> int:
    r = get_redis()
    return int(r.llen(QUEUE_KEY))


def pop_job_id() -> Optional[str]:
    r = get_redis()
    v = r.lpop(QUEUE_KEY)
    if not v:
        return None
    return v.decode("utf-8")


def get_job_payload(job_id: str) -> Tuple[str, bytes]:
    r = get_redis()
    filename_b = r.hget(JOB_META_KEY, job_id)
    if not filename_b:
        filename = f"{job_id}.jpg"
    else:
        filename = filename_b.decode("utf-8")

    img = r.get(JOB_IMAGE_PREFIX + job_id)
    if not img:
        raise FileNotFoundError("Image bytes missing in Redis")

    return filename, img


def mark_done(job_id: str, filename: str, created_at: float, processed_at: float, result: Dict[str, Any]) -> None:
    upsert_job(job_id=job_id, filename=filename, status="done", created_at=created_at, processed_at=processed_at, result=result)


def mark_failed(job_id: str, filename: str, created_at: float, processed_at: float, error: str) -> None:
    upsert_job(
        job_id=job_id,
        filename=filename,
        status="failed",
        created_at=created_at,
        processed_at=processed_at,
        result={"error": error},
    )
