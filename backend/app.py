import time
from typing import Optional, Any, Dict, List

from fastapi import FastAPI, UploadFile, File, Query, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from backend.types import InferResponse, EnqueueResponse, JobStatusResponse, ProcessResponse
from backend.inference import infer_image_bytes
from backend.queueing import (
    enqueue_image,
    queue_length,
    is_consumer_enabled,
    set_consumer_enabled,
    pop_job_id,
    get_job_payload,
    mark_done,
    mark_failed,
)
from backend.storage import get_job, list_results, ensure_db


app = FastAPI(title="ANPR API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
def on_startup() -> None:
    ensure_db()


@app.get("/health")
def health() -> Dict[str, str]:
    return {"status": "ok"}


@app.post("/infer-sync", response_model=InferResponse)
async def infer_sync(file: UploadFile = File(...)) -> InferResponse:
    b = await file.read()
    r = infer_image_bytes(b, filename=file.filename or "upload.jpg")
    return InferResponse(
        filename=r["filename"],
        pred_text=r["pred_text"],
        elapsed_ms=float(r["elapsed_ms"]),
        ocr_engine=r["ocr_engine"],
        device=r["device"],
        pred_bbox=r.get("pred_bbox"),
    )


@app.post("/queue/enqueue", response_model=EnqueueResponse)
async def queue_enqueue(file: UploadFile = File(...)) -> EnqueueResponse:
    b = await file.read()
    job_id = enqueue_image(filename=file.filename or "upload.jpg", image_bytes=b)
    return EnqueueResponse(job_id=job_id, filename=file.filename or "upload.jpg", status="queued")


@app.get("/queue/pending")
def queue_pending() -> Dict[str, Any]:
    return {
        "pending": queue_length(),
        "consumer_enabled": is_consumer_enabled(),
    }


@app.post("/queue/consumer/enable")
def consumer_enable() -> Dict[str, Any]:
    set_consumer_enabled(True)
    return {"consumer_enabled": True}


@app.post("/queue/consumer/disable")
def consumer_disable() -> Dict[str, Any]:
    set_consumer_enabled(False)
    return {"consumer_enabled": False}


@app.post("/queue/process", response_model=ProcessResponse)
def queue_process(max_jobs: int = Query(10, ge=1, le=500)) -> ProcessResponse:
    enabled = is_consumer_enabled()
    if not enabled:
        return ProcessResponse(
            enabled=False,
            processed=0,
            failed=0,
            remaining_in_queue=queue_length(),
            processed_job_ids=[],
        )

    processed = 0
    failed = 0
    processed_job_ids: List[str] = []

    for _ in range(max_jobs):
        job_id = pop_job_id()
        if not job_id:
            break

        created_at = time.time()
        processed_at = time.time()

        try:
            filename, img_bytes = get_job_payload(job_id)
            result = infer_image_bytes(img_bytes, filename=filename)
            mark_done(
                job_id=job_id,
                filename=filename,
                created_at=created_at,
                processed_at=processed_at,
                result=result,
            )
            processed += 1
            processed_job_ids.append(job_id)
        except Exception as e:
            try:
                filename = filename if "filename" in locals() else "unknown"
            except Exception:
                filename = "unknown"
            mark_failed(
                job_id=job_id,
                filename=filename,
                created_at=created_at,
                processed_at=processed_at,
                error=str(e),
            )
            failed += 1
            processed_job_ids.append(job_id)

    return ProcessResponse(
        enabled=True,
        processed=processed,
        failed=failed,
        remaining_in_queue=queue_length(),
        processed_job_ids=processed_job_ids,
    )


@app.get("/queue/status/{job_id}", response_model=JobStatusResponse)
def queue_status(job_id: str) -> JobStatusResponse:
    row = get_job(job_id)
    if row is None:
        raise HTTPException(status_code=404, detail="Job not found")
    return JobStatusResponse(**row)


@app.get("/results")
def results(limit: int = 100, offset: int = 0) -> Dict[str, Any]:
    items = list_results(limit=limit, offset=offset)
    return {"items": items, "limit": limit, "offset": offset}
