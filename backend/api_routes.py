import os
from typing import List, Dict, Any

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse

from backend.eval_runner import eval_val, speed_test, calculate_final_grade, list_val_images
from backend.types import EvalSummary


def _project_root() -> str:
    return os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def _outputs_dir() -> str:
    return os.path.join(_project_root(), "outputs")


def _vis_dir() -> str:
    return os.path.join(_outputs_dir(), "visualizations")


router = APIRouter(prefix="/api", tags=["api"])

_LAST_RESULTS: Dict[str, Any] = {}


@router.get("/results")
def get_results():
    if not _LAST_RESULTS:
        raise HTTPException(status_code=404, detail="No results yet. Run evaluation first.")
    return _LAST_RESULTS


@router.post("/evaluate")
def run_evaluate():
    vis_dir = _vis_dir()
    os.makedirs(vis_dir, exist_ok=True)

    val_results = eval_val()
    speed_sec = speed_test(sample_size=100)

    accuracy = float(val_results["accuracy_percent"])
    mean_iou = float(val_results["mean_iou"])
    iou_hit_rate = float(val_results["iou_hit_rate_percent"])

    grade = float(calculate_final_grade(accuracy, speed_sec))

    payload = EvalSummary(
        total_images=int(val_results["total_images"]),
        correct_images=int(val_results["correct_images"]),
        accuracy_percent=accuracy,
        mean_iou=mean_iou,
        iou_hit_rate_percent=iou_hit_rate,
        time_100_images_sec=float(speed_sec),
        final_grade=grade,
        results=val_results["results"],
    ).model_dump()

    _LAST_RESULTS.clear()
    _LAST_RESULTS.update(payload)

    return payload


@router.get("/visualizations")
def list_visualizations():
    vis_dir = _vis_dir()
    if not os.path.isdir(vis_dir):
        return {"files": []}

    files = []
    for fn in os.listdir(vis_dir):
        if fn.lower().endswith((".jpg", ".jpeg", ".png", ".webp")):
            files.append(fn)

    files.sort()
    return {"files": files}


@router.get("/visualizations/{filename}")
def get_visualization_file(filename: str):
    vis_dir = _vis_dir()
    path = os.path.join(vis_dir, filename)

    if not os.path.isfile(path):
        raise HTTPException(status_code=404, detail="File not found")

    return FileResponse(path)


@router.get("/val-images")
def get_val_images():
    return {"files": list_val_images()}
