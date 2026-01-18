import os
from datetime import datetime
from celery import Celery

from .settings import CELERY_BROKER_URL, CELERY_RESULT_BACKEND
from .db import get_session, init_db
from .models import Job
from .inference import infer_image_bytes

celery_app = Celery(
    "anpr",
    broker=CELERY_BROKER_URL,
    backend=CELERY_RESULT_BACKEND,
)

@celery_app.task(name="anpr.process_job")
def process_job(job_id: int) -> dict:
    init_db()
    with get_session() as session:
        job = session.get(Job, job_id)
        if job is None:
            return {"ok": False, "error": "job not found"}

        job.status = "processing"
        session.add(job)
        session.commit()

        try:
            with open(job.image_path, "rb") as f:
                b = f.read()

            r = infer_image_bytes(b, filename=job.filename)

            job.status = "done"
            job.pred_text = r.get("pred_text")
            job.gt_text = r.get("gt_text")
            job.iou = r.get("iou")
            job.correct = r.get("correct")
            job.elapsed_ms = r.get("elapsed_ms")
            job.finished_at = datetime.utcnow()
            job.error = None

            session.add(job)
            session.commit()

            return {"ok": True, "job_id": job_id}

        except Exception as e:
            job.status = "error"
            job.error = str(e)
            job.finished_at = datetime.utcnow()
            session.add(job)
            session.commit()
            return {"ok": False, "job_id": job_id, "error": str(e)}
