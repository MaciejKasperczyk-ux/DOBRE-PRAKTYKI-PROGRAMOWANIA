import os
import time
from typing import Any, Dict, Optional, Tuple

import cv2
import numpy as np
from ultralytics import YOLO

from plate_rules import clean_plate, match_plate

from evaluate import (
    resolve_weights_path,
    yolo_best_bbox_from_result,
    clip_bbox_xyxy,
    rotate_bound,
    tighten_plate_roi,
    ocr_cached,
    init_ocr,
    OCR_USE_EASYOCR,
    OCR_GPU,
)


MODEL: Optional[YOLO] = None
OCR_READY = False


def init_model() -> None:
    global MODEL, OCR_READY
    if MODEL is None:
        weights_path = resolve_weights_path()
        MODEL = YOLO(weights_path)
        try:
            MODEL.fuse()
        except Exception:
            pass
    if OCR_USE_EASYOCR and not OCR_READY:
        init_ocr()
        OCR_READY = True


def _decode_image(image_bytes: bytes) -> np.ndarray:
    arr = np.frombuffer(image_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Failed to decode image")
    return img


def infer_image_bytes(image_bytes: bytes, filename: str = "upload.jpg") -> Dict[str, Any]:
    init_model()
    assert MODEL is not None

    t0 = time.perf_counter()
    img = _decode_image(image_bytes)
    h, w = img.shape[:2]

    pred = MODEL.predict(source=img, verbose=False, conf=0.25, iou=0.45, device=0)[0]
    pred_bbox = yolo_best_bbox_from_result(pred)

    pred_text_raw = ""
    if pred_bbox is not None:
        pred_bbox = clip_bbox_xyxy(pred_bbox, w, h)
        x1, y1, x2, y2 = pred_bbox
        roi = img[y1:y2, x1:x2]
        if roi.size > 0:
            roi = tighten_plate_roi(roi)
            pred_text_raw = ocr_cached(filename, pred_bbox, roi, use_cache=False, fast_only=False)

    pred_final = clean_plate(pred_text_raw)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    return {
        "filename": filename,
        "pred_text": pred_final,
        "pred_bbox": pred_bbox,
        "elapsed_ms": elapsed_ms,
        "ocr_engine": "easyocr" if OCR_USE_EASYOCR else "tesseract",
        "device": "cuda" if OCR_GPU else "cpu",
    }
