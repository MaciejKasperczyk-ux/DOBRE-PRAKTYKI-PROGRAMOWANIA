from __future__ import annotations
import sys

import os
import re
import subprocess
from typing import Dict, List, Optional


ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
OUTPUT_DIR = os.path.join(ROOT_DIR, "outputs")
REPORT_PATH = os.path.join(OUTPUT_DIR, "report.txt")


def calculate_final_grade(accuracy_percent: float, processing_time_sec: float) -> float:
    if accuracy_percent < 60 or processing_time_sec > 60:
        return 2.0
    accuracy_norm = (accuracy_percent - 60) / 40
    time_norm = (60 - processing_time_sec) / 50
    score = 0.7 * accuracy_norm + 0.3 * time_norm
    grade = 2.0 + 3.0 * score
    return round(grade * 2) / 2


def list_val_images() -> List[str]:
    val_dir = os.path.join(ROOT_DIR, "dataset_yolo", "images", "val")
    if not os.path.isdir(val_dir):
        return []
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    items = [f for f in os.listdir(val_dir) if os.path.splitext(f)[1].lower() in exts]
    items.sort()
    return items


def _run_evaluate_py() -> None:
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    cmd = [sys.executable, os.path.join(ROOT_DIR, "evaluate.py")]

    p = subprocess.run(cmd, cwd=ROOT_DIR, capture_output=True, text=True)
    if p.returncode != 0:
        raise RuntimeError(f"evaluate.py failed\nSTDOUT:\n{p.stdout}\nSTDERR:\n{p.stderr}")


def _parse_report_txt() -> Dict:
    if not os.path.isfile(REPORT_PATH):
        raise FileNotFoundError("outputs/report.txt not found. Run evaluate first.")

    val_images = 0
    accuracy = 0.0
    mean_iou = 0.0
    iou_hit_threshold = 0.50
    iou_hit_rate = 0.0
    time_100 = 0.0

    details: List[Dict] = []
    in_details = False

    with open(REPORT_PATH, "r", encoding="utf-8") as f:
        for raw in f:
            line = raw.strip()
            if not line:
                continue

            if line.lower().startswith("per-image details"):
                in_details = True
                continue

            if not in_details:
                m = re.match(r"^Val images:\s*(\d+)$", line)
                if m:
                    val_images = int(m.group(1))
                    continue

                m = re.match(r"^OCR accuracy \(%\):\s*([0-9.]+)$", line)
                if m:
                    accuracy = float(m.group(1))
                    continue

                m = re.match(r"^Mean IoU:\s*([0-9.]+)$", line)
                if m:
                    mean_iou = float(m.group(1))
                    continue

                m = re.match(r"^IoU >=\s*([0-9.]+)\s*\(%\):\s*([0-9.]+)$", line)
                if m:
                    iou_hit_threshold = float(m.group(1))
                    iou_hit_rate = float(m.group(2))
                    continue

                m = re.match(r"^Time for\s*(\d+)\s*images \(s\):\s*([0-9.]+)$", line)
                if m:
                    time_100 = float(m.group(2))
                    continue

                continue

            parts = [p.strip() for p in line.split("|")]
            if len(parts) < 5:
                continue

            filename = parts[0]
            gt = parts[1].replace("GT=", "").strip()
            pred = parts[2].replace("PRED=", "").strip()

            iou_str = parts[3].replace("IoU=", "").strip()
            ok_str = parts[4].replace("OK=", "").strip()

            try:
                iou_val = float(iou_str)
            except Exception:
                iou_val = 0.0

            ok = ok_str in ("1", "true", "True")

            details.append(
                {
                    "filename": filename,
                    "gt_text": gt,
                    "pred_text": pred,
                    "iou": iou_val,
                    "ok": ok,
                }
            )

    return {
        "val_images": int(val_images),
        "accuracy_percent": float(accuracy),
        "mean_iou": float(mean_iou),
        "iou_hit_threshold": float(iou_hit_threshold),
        "iou_hit_rate_percent": float(iou_hit_rate),
        "speed_images": 100,
        "speed_time_sec": float(time_100),
        "details": details,
    }


def eval_val(limit: Optional[int] = None, save_debug: int = 0) -> Dict:
    _ = save_debug
    _run_evaluate_py()
    data = _parse_report_txt()
    if limit is not None and limit > 0:
        data["details"] = data["details"][:limit]
    return data


def speed_test(n: int = 100, workers: int = 1) -> Dict:
    _ = workers
    data = _parse_report_txt()
    return {
        "speed_images": int(n),
        "speed_time_sec": float(data["speed_time_sec"]),
    }
def read_last_report() -> Dict:
    return _parse_report_txt()
