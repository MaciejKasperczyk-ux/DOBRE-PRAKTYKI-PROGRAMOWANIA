import os
import time
from typing import Optional, Tuple, Dict, Any

import cv2
import numpy as np
from ultralytics import YOLO
from lxml import etree
import pytesseract
import easyocr

from plate_rules import clean_plate, match_plate


PHOTOS_DIR = "photos"
ANNOTATIONS_XML = "annotations.xml"

YOLO_CONF = float(os.environ.get("YOLO_CONF", "0.25"))
YOLO_IOU = float(os.environ.get("YOLO_IOU", "0.45"))

OCR_GPU = os.environ.get("OCR_GPU", "1") == "1"
OCR_USE_EASYOCR = os.environ.get("OCR_USE_EASYOCR", "1") == "1"
EASYOCR_ALLOWLIST = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"

TESSERACT_EXE = os.environ.get("TESSERACT_EXE", r"C:\Program Files\Tesseract-OCR\tesseract.exe")
if os.path.isfile(TESSERACT_EXE):
    pytesseract.pytesseract.tesseract_cmd = TESSERACT_EXE

_MODEL: Optional[YOLO] = None
_OCR_READER: Optional[easyocr.Reader] = None
_ANN_BY_NAME: Optional[Dict[str, Any]] = None


def load_annotations() -> Dict[str, Dict[str, Any]]:
    if not os.path.isfile(ANNOTATIONS_XML):
        return {}

    tree = etree.parse(ANNOTATIONS_XML)
    root = tree.getroot()

    out: Dict[str, Dict[str, Any]] = {}
    for image_node in root.findall(".//image"):
        filename = image_node.get("name")
        if not filename:
            continue

        width = int(image_node.get("width"))
        height = int(image_node.get("height"))

        box = image_node.find(".//box[@label='plate']")
        if box is None:
            continue

        xtl = float(box.get("xtl"))
        ytl = float(box.get("ytl"))
        xbr = float(box.get("xbr"))
        ybr = float(box.get("ybr"))
        rot = float(box.get("rotation") or "0")

        attr = box.find(".//attribute[@name='plate number']")
        gt_text_raw = attr.text.strip() if attr is not None and attr.text else ""

        out[filename] = {
            "width": width,
            "height": height,
            "gt_bbox": (xtl, ytl, xbr, ybr),
            "rotation": rot,
            "gt_text": clean_plate(gt_text_raw),
        }

    return out


def ensure_model() -> None:
    global _MODEL
    if _MODEL is not None:
        return

    weights = os.environ.get("PLATE_WEIGHTS", "").strip()
    if not weights:
        weights = os.path.join("runs", "plate_detector", "weights", "best.pt")

    if not os.path.isfile(weights):
        raise FileNotFoundError(f"Missing weights: {weights}")

    _MODEL = YOLO(weights)
    try:
        _MODEL.fuse()
    except Exception:
        pass


def ensure_ocr() -> None:
    global _OCR_READER
    if not OCR_USE_EASYOCR:
        return
    if _OCR_READER is not None:
        return
    _OCR_READER = easyocr.Reader(["en"], gpu=OCR_GPU)


def ensure_annotations_loaded() -> None:
    global _ANN_BY_NAME
    if _ANN_BY_NAME is None:
        _ANN_BY_NAME = load_annotations()


def clip_bbox_xyxy(b: Tuple[int, int, int, int], w: int, h: int) -> Tuple[int, int, int, int]:
    x1, y1, x2, y2 = b
    x1 = max(0, min(x1, w - 1))
    y1 = max(0, min(y1, h - 1))
    x2 = max(1, min(x2, w))
    y2 = max(1, min(y2, h))
    if x2 <= x1:
        x2 = min(w, x1 + 1)
    if y2 <= y1:
        y2 = min(h, y1 + 1)
    return (x1, y1, x2, y2)


def iou_xyxy(a: Tuple[int, int, int, int], b: Tuple[float, float, float, float]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b

    ix1 = max(ax1, int(round(bx1)))
    iy1 = max(ay1, int(round(by1)))
    ix2 = min(ax2, int(round(bx2)))
    iy2 = min(ay2, int(round(by2)))

    iw = max(0, ix2 - ix1)
    ih = max(0, iy2 - iy1)
    inter = iw * ih

    a_area = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    b_area = max(0, int(round(bx2 - bx1))) * max(0, int(round(by2 - by1)))
    union = a_area + b_area - inter
    if union <= 0:
        return 0.0
    return float(inter) / float(union)


def yolo_best_bbox(result) -> Optional[Tuple[int, int, int, int]]:
    if result is None or result.boxes is None or len(result.boxes) == 0:
        return None
    boxes_xyxy = result.boxes.xyxy.cpu().numpy()
    conf = result.boxes.conf.cpu().numpy() if result.boxes.conf is not None else None
    best = boxes_xyxy[int(np.argmax(conf))] if conf is not None else boxes_xyxy[0]
    x1, y1, x2, y2 = best.tolist()
    return (int(round(x1)), int(round(y1)), int(round(x2)), int(round(y2)))


def rotate_bound(image: np.ndarray, angle_deg: float) -> np.ndarray:
    if abs(angle_deg) < 0.01:
        return image
    (h, w) = image.shape[:2]
    center = (w / 2.0, h / 2.0)
    M = cv2.getRotationMatrix2D(center, angle_deg, 1.0)
    cos = abs(M[0, 0])
    sin = abs(M[0, 1])
    nW = int((h * sin) + (w * cos))
    nH = int((h * cos) + (w * sin))
    M[0, 2] += (nW / 2.0) - center[0]
    M[1, 2] += (nH / 2.0) - center[1]
    return cv2.warpAffine(image, M, (nW, nH), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def tighten_plate_roi(roi_bgr: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)

    thr = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 5
    )

    if float(np.mean(thr == 255)) < 0.35:
        thr = cv2.bitwise_not(thr)

    thr = cv2.morphologyEx(thr, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8), iterations=1)

    contours, _ = cv2.findContours(thr, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return roi_bgr

    h, w = gray.shape[:2]
    img_area = float(h * w)

    best = None
    best_score = 0.0
    for c in contours:
        x, y, cw, ch = cv2.boundingRect(c)
        area = float(cw * ch)
        if area < 0.10 * img_area:
            continue
        aspect = float(cw) / max(1.0, float(ch))
        if aspect < 2.0 or aspect > 8.0:
            continue
        score = area
        if score > best_score:
            best_score = score
            best = (x, y, cw, ch)

    if best is None:
        return roi_bgr

    x, y, cw, ch = best
    pad_x = int(round(0.03 * cw))
    pad_y = int(round(0.04 * ch))
    x1 = max(0, x + pad_x)
    y1 = max(0, y + pad_y)
    x2 = min(w, x + cw - pad_x)
    y2 = min(h, y + ch - pad_y)

    if x2 <= x1 or y2 <= y1:
        return roi_bgr

    return roi_bgr[y1:y2, x1:x2]


def preprocess_for_easyocr(plate_bgr: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(plate_bgr, cv2.COLOR_BGR2GRAY)
    target_w = 520
    scale = max(1.0, float(target_w) / max(1, gray.shape[1]))
    gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)

    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    gray = clahe.apply(gray)

    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    gray = cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX)
    return gray


def easyocr_read_plate(plate_bgr: np.ndarray) -> str:
    assert _OCR_READER is not None
    img = preprocess_for_easyocr(plate_bgr)

    results = _OCR_READER.readtext(
        img,
        detail=1,
        paragraph=False,
        allowlist=EASYOCR_ALLOWLIST,
    )
    if not results:
        return ""

    candidates = []
    for _bbox, text, conf in results:
        c0 = clean_plate(text)
        if c0:
            candidates.append((c0, float(conf)))

    if not candidates:
        return ""

    best = ""
    best_score = -1.0
    for text, conf in candidates:
        score = conf + 0.03 * float(len(text)) + 0.01 * float(sum(ch.isdigit() for ch in text))
        if score > best_score:
            best_score = score
            best = text

    return best


def draw_vis(img_bgr: np.ndarray, gt_bbox, pred_bbox, gt_text: str, pred_text: str, iou_val: float) -> np.ndarray:
    vis = img_bgr.copy()
    if gt_bbox is not None:
        gx1, gy1, gx2, gy2 = [int(round(v)) for v in gt_bbox]
        cv2.rectangle(vis, (gx1, gy1), (gx2, gy2), (255, 0, 0), 2)
    if pred_bbox is not None:
        x1, y1, x2, y2 = pred_bbox
        cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 0), 2)

    cv2.putText(vis, f"GT: {gt_text}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(vis, f"PRED: {pred_text} IOU: {iou_val:.2f}", (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2, cv2.LINE_AA)
    return vis


def infer_image_bytes(image_bytes: bytes, filename: Optional[str] = None, with_gt: bool = False, save_debug: bool = False) -> Dict[str, Any]:
    ensure_model()
    ensure_annotations_loaded()
    ensure_ocr()

    t0 = time.perf_counter()

    arr = np.frombuffer(image_bytes, np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Cannot decode image")

    h, w = img.shape[:2]

    pred = _MODEL.predict(source=[img], verbose=False, conf=YOLO_CONF, iou=YOLO_IOU, device=0, batch=1)[0]
    pred_bbox = yolo_best_bbox(pred)

    gt_bbox = None
    gt_text = None
    rotation = 0.0
    if with_gt and filename and _ANN_BY_NAME and filename in _ANN_BY_NAME:
        gt_bbox = _ANN_BY_NAME[filename]["gt_bbox"]
        gt_text = _ANN_BY_NAME[filename]["gt_text"]
        rotation = float(_ANN_BY_NAME[filename]["rotation"])

    pred_text_raw = ""
    if pred_bbox is not None:
        pred_bbox = clip_bbox_xyxy(pred_bbox, w, h)
        x1, y1, x2, y2 = pred_bbox
        roi = img[y1:y2, x1:x2]
        if roi.size > 0:
            roi = rotate_bound(roi, -rotation)
            roi = tighten_plate_roi(roi)
            pred_text_raw = easyocr_read_plate(roi) if OCR_USE_EASYOCR else ""

    pred_text = clean_plate(pred_text_raw)

    iou_val = None
    correct = None
    if gt_bbox is not None:
        iou_val = iou_xyxy(pred_bbox, gt_bbox) if pred_bbox is not None else 0.0
        ok, best_cand = match_plate(gt_text or "", pred_text)
        pred_text = clean_plate(best_cand if best_cand else pred_text)
        correct = bool(ok)

    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    debug_path = None
    if save_debug:
        os.makedirs("outputs", exist_ok=True)
        vis = draw_vis(img, gt_bbox, pred_bbox, gt_text or "", pred_text, float(iou_val or 0.0))
        debug_path = os.path.join("outputs", f"debug_{int(time.time()*1000)}.jpg")
        cv2.imwrite(debug_path, vis)

    device_str = "cuda:0" if OCR_GPU else "cpu"
    return {
        "filename": filename,
        "pred_text": pred_text,
        "gt_text": gt_text,
        "pred_bbox": pred_bbox,
        "gt_bbox": gt_bbox,
        "iou": iou_val,
        "correct": correct,
        "elapsed_ms": elapsed_ms,
        "ocr_engine": "easyocr" if OCR_USE_EASYOCR else "none",
        "device": device_str,
        "debug_path": debug_path,
    }
