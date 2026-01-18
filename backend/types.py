from typing import Optional, List, Tuple, Dict, Any
from pydantic import BaseModel


class InferResponse(BaseModel):
    filename: str
    pred_text: str
    gt_text: Optional[str] = None
    iou: Optional[float] = None
    correct: Optional[bool] = None
    pred_bbox: Optional[Tuple[int, int, int, int]] = None
    gt_bbox: Optional[Tuple[float, float, float, float]] = None
    elapsed_ms: float
    ocr_engine: str
    device: str


class EnqueueResponse(BaseModel):
    job_id: str
    filename: str
    status: str


class JobStatusResponse(BaseModel):
    job_id: str
    filename: Optional[str] = None
    status: str
    created_at: Optional[float] = None
    processed_at: Optional[float] = None
    result: Optional[Dict[str, Any]] = None


class ProcessResponse(BaseModel):
    enabled: bool
    processed: int
    failed: int
    remaining_in_queue: int
    processed_job_ids: List[str]
