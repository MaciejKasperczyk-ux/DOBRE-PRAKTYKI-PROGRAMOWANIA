from __future__ import annotations

from typing import List, Optional, Tuple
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


class EvalItem(BaseModel):
    filename: str
    gt_text: str
    pred_text: str
    iou: float
    ok: bool
    img_url: str
    vis_url: str
    roi_url: str


class EvalSummary(BaseModel):
    val_images: int
    accuracy_percent: float
    mean_iou: float
    iou_hit_threshold: float
    iou_hit_rate_percent: float
    speed_images: int
    speed_time_sec: float
    final_grade: float
    details: List[EvalItem]
