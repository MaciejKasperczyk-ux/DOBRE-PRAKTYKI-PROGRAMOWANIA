from typing import Optional
from datetime import datetime
from sqlmodel import SQLModel, Field

class Job(SQLModel, table=True):
    id: Optional[int] = Field(default=None, primary_key=True)
    status: str = Field(default="queued", index=True)
    filename: str
    image_path: str

    pred_text: Optional[str] = None
    gt_text: Optional[str] = None
    iou: Optional[float] = None
    correct: Optional[bool] = None
    elapsed_ms: Optional[float] = None

    error: Optional[str] = None
    created_at: datetime = Field(default_factory=datetime.utcnow)
    finished_at: Optional[datetime] = None
