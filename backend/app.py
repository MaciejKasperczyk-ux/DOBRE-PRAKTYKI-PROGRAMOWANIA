import os
from typing import Optional, List

from fastapi import FastAPI, UploadFile, File, Query, Request
from fastapi.responses import JSONResponse, FileResponse, HTMLResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from backend.types import InferResponse, EvalSummary, EvalItem
from backend.inference import infer_image_bytes
from backend.eval_runner import eval_val, speed_test, calculate_final_grade, list_val_images


app = FastAPI(title="ANPR API", version="1.0.0")

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
WEB_DIR = os.path.join(ROOT_DIR, "backend", "web")
TEMPLATES_DIR = os.path.join(WEB_DIR, "templates")
STATIC_DIR = os.path.join(WEB_DIR, "static")

OUTPUT_DIR = os.path.join(ROOT_DIR, "outputs")
VIS_DIR = os.path.join(OUTPUT_DIR, "visualizations")

templates = Jinja2Templates(directory=TEMPLATES_DIR)

app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/", response_class=HTMLResponse)
def home(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/infer", response_model=InferResponse)
async def infer(
    file: UploadFile = File(...),
    with_gt: bool = Query(False),
    save_debug: bool = Query(False),
):
    b = await file.read()
    r = infer_image_bytes(b, filename=file.filename, with_gt=with_gt, save_debug=save_debug)
    return InferResponse(
        filename=r["filename"],
        pred_text=r["pred_text"],
        gt_text=r.get("gt_text"),
        iou=r.get("iou"),
        correct=r.get("correct"),
        pred_bbox=r.get("pred_bbox"),
        gt_bbox=r.get("gt_bbox"),
        elapsed_ms=float(r["elapsed_ms"]),
        ocr_engine=r["ocr_engine"],
        device=r["device"],
    )


@app.get("/dataset/val")
def dataset_val(limit: int = 50, offset: int = 0) -> dict:
    names = list_val_images()
    slice_ = names[offset : offset + limit]
    return {"total": len(names), "items": slice_}


@app.get("/dataset/image")
def dataset_image(name: str):
    p = os.path.join(ROOT_DIR, "photos", name)
    if not os.path.isfile(p):
        return JSONResponse({"error": "not found"}, status_code=404)
    return FileResponse(p)


def _details_to_items(details: List[dict]) -> List[EvalItem]:
    items: List[EvalItem] = []
    for d in details:
        fn = d["filename"]
        items.append(
            EvalItem(
                filename=fn,
                gt_text=d["gt_text"],
                pred_text=d["pred_text"],
                iou=float(d["iou"]),
                ok=bool(d["ok"]),
                img_url=f"/dataset/image?name={fn}",
                vis_url=f"/api/visualizations/vis_{fn}",
                roi_url=f"/api/visualizations/roi_{fn}",
            )
        )
    return items


@app.post("/api/evaluate", response_model=EvalSummary)
def api_evaluate(limit: Optional[int] = None, save_debug: int = 0):
    e = eval_val(limit=limit, save_debug=save_debug)
    s = speed_test(n=100, workers=1)
    grade = calculate_final_grade(e["accuracy_percent"], s["speed_time_sec"])

    return EvalSummary(
        val_images=int(e["val_images"]),
        accuracy_percent=float(e["accuracy_percent"]),
        mean_iou=float(e["mean_iou"]),
        iou_hit_threshold=float(e["iou_hit_threshold"]),
        iou_hit_rate_percent=float(e["iou_hit_rate_percent"]),
        speed_images=int(s["speed_images"]),
        speed_time_sec=float(s["speed_time_sec"]),
        final_grade=float(grade),
        details=_details_to_items(e["details"]),
    )


@app.get("/api/results")
def api_results():
    report_path = os.path.join(OUTPUT_DIR, "report.txt")
    if not os.path.isfile(report_path):
        return {"exists": False, "items": []}
    from backend.eval_runner import read_last_report
    data = read_last_report()

    return {"exists": True, "items": _details_to_items(data["details"])}


@app.get("/api/visualizations")
def api_visualizations():
    if not os.path.isdir(VIS_DIR):
        return {"items": []}
    exts = {".jpg", ".jpeg", ".png"}
    files = [f for f in os.listdir(VIS_DIR) if os.path.splitext(f)[1].lower() in exts]
    files.sort()
    return {"items": [f"/api/visualizations/{fn}" for fn in files]}


@app.get("/api/visualizations/{name}")
def api_visualization_file(name: str):
    p = os.path.join(VIS_DIR, name)
    if not os.path.isfile(p):
        return JSONResponse({"error": "not found"}, status_code=404)
    return FileResponse(p)
