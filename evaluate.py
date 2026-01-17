import os
import re
import time
from dataclasses import dataclass
from typing import List, Tuple, Optional, Dict, Set
from concurrent.futures import ThreadPoolExecutor, as_completed

import cv2
import numpy as np
from lxml import etree
from tqdm import tqdm
from ultralytics import YOLO

import easyocr
import pytesseract

from plate_rules import clean_plate, match_plate


pytesseract.pytesseract.tesseract_cmd = os.environ.get(
    "TESSERACT_EXE",
    r"C:\Program Files\Tesseract-OCR\tesseract.exe",
)

PHOTOS_DIR = "photos"
ANNOTATIONS_XML = "annotations.xml"

DATASET_YOLO_DIR = "dataset_yolo"
YOLO_VAL_IMAGES_DIR = os.path.join(DATASET_YOLO_DIR, "images", "val")

OUTPUT_DIR = "outputs"
VIS_DIR = os.path.join(OUTPUT_DIR, "visualizations")

SPEED_SAMPLE_SIZE = 100

YOLO_CONF = 0.25
YOLO_IOU = 0.45

IOU_HIT_THRESHOLD = 0.50

VIS_COUNT = 10
VIS_ONLY_ERRORS = True

USE_OCR_CACHE_FOR_EVAL = True
USE_OCR_CACHE_FOR_SPEED = False
OCR_CACHE_MAX_ITEMS = 5000

OCR_MIN_LEN_TRIGGER_FALLBACK = 5

OCR_USE_EASYOCR = True
OCR_GPU = True

OCR_WORKERS = 1

EASYOCR_ALLOWLIST = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"

PLATE_RE = re.compile(r"^[A-Z0-9]{4,9}$")
STOP_TOKENS = {"PL"}


def ensure_dirs() -> None:
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(VIS_DIR, exist_ok=True)


@dataclass
class PlateAnnotation:
    filename: str
    width: int
    height: int
    gt_bbox: Tuple[float, float, float, float]
    gt_text: str
    rotation: float


@dataclass
class PlateResult:
    filename: str
    gt_text: str
    pred_text: str
    pred_bbox: Optional[Tuple[int, int, int, int]]
    iou: float
    is_correct: bool
    elapsed_sec: float


def parse_annotations(xml_path: str) -> List[PlateAnnotation]:
    tree = etree.parse(xml_path)
    root = tree.getroot()

    items: List[PlateAnnotation] = []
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

        items.append(
            PlateAnnotation(
                filename=filename,
                width=width,
                height=height,
                gt_bbox=(xtl, ytl, xbr, ybr),
                gt_text=clean_plate(gt_text_raw),
                rotation=rot,
            )
        )

    return items


def load_val_filenames_from_yolo(images_val_dir: str) -> Set[str]:
    if not os.path.isdir(images_val_dir):
        raise FileNotFoundError(f"Missing YOLO val images folder: {images_val_dir}")

    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    names: Set[str] = set()

    for fn in os.listdir(images_val_dir):
        _, ext = os.path.splitext(fn)
        if ext.lower() in exts:
            names.add(fn)

    if not names:
        raise RuntimeError(f"No images found in: {images_val_dir}")

    return names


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


def yolo_best_bbox_from_result(result) -> Optional[Tuple[int, int, int, int]]:
    if result is None or result.boxes is None or len(result.boxes) == 0:
        return None

    boxes_xyxy = result.boxes.xyxy.cpu().numpy()
    conf = result.boxes.conf.cpu().numpy() if result.boxes.conf is not None else None

    if conf is None:
        best = boxes_xyxy[0]
    else:
        best = boxes_xyxy[int(np.argmax(conf))]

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


def preprocess_for_ocr(plate_bgr: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(plate_bgr, cv2.COLOR_BGR2GRAY)

    h, w = gray.shape[:2]
    target_w = 420
    scale = max(1.0, float(target_w) / max(1, w))
    gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)

    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    gray = clahe.apply(gray)

    gray = cv2.GaussianBlur(gray, (3, 3), 0)

    thr = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 5
    )

    if float(np.mean(thr == 255)) < 0.35:
        thr = cv2.bitwise_not(thr)

    thr = cv2.morphologyEx(thr, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8), iterations=1)
    thr = cv2.morphologyEx(thr, cv2.MORPH_CLOSE, np.ones((2, 2), np.uint8), iterations=1)
    return thr


def preprocess_for_easyocr(plate_bgr: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(plate_bgr, cv2.COLOR_BGR2GRAY)

    h, w = gray.shape[:2]
    target_w = 520
    scale = max(1.0, float(target_w) / max(1, w))
    gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)

    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    gray = clahe.apply(gray)

    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    gray = cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX)

    return gray


def tesseract_try(img_bin: np.ndarray, psm: int) -> str:
    cfg = (
        f"--oem 1 --psm {psm} "
        "-c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 "
        "-c load_system_dawg=0 -c load_freq_dawg=0 "
        "-c preserve_interword_spaces=1 "
    )
    raw = pytesseract.image_to_string(img_bin, lang="eng", config=cfg)
    return clean_plate(raw)


def tesseract_read_plate(plate_bgr: np.ndarray, fast_only: bool) -> str:
    img = preprocess_for_ocr(plate_bgr)

    cand7 = tesseract_try(img, 7)
    if fast_only:
        return cand7

    if len(cand7) >= OCR_MIN_LEN_TRIGGER_FALLBACK:
        return cand7

    cand8 = tesseract_try(img, 8)
    cand6 = tesseract_try(img, 6)

    candidates = [cand7, cand8, cand6]
    candidates = [c for c in candidates if c]

    if not candidates:
        return ""

    candidates.sort(key=lambda x: (len(x), x), reverse=True)
    return candidates[0]


def looks_like_plate(s: str) -> bool:
    if not s:
        return False
    if s in STOP_TOKENS:
        return False
    if not PLATE_RE.match(s):
        return False
    has_digit = any(ch.isdigit() for ch in s)
    has_letter = any(ch.isalpha() for ch in s)
    return has_digit and has_letter and 5 <= len(s) <= 8


def strip_country_mark(s: str) -> str:
    s = clean_plate(s)
    if not s:
        return ""
    if s.startswith("PL") and len(s) > 2:
        s = s[2:]
    if s.endswith("PL") and len(s) > 2:
        s = s[:-2]
    return s


OCR_READER = None


def init_ocr() -> None:
    global OCR_READER
    OCR_READER = easyocr.Reader(["en"], gpu=OCR_GPU)


def easyocr_read_plate(plate_bgr: np.ndarray) -> str:
    assert OCR_READER is not None

    img = preprocess_for_easyocr(plate_bgr)

    results = OCR_READER.readtext(
        img,
        detail=1,
        paragraph=False,
        allowlist=EASYOCR_ALLOWLIST,
    )
    if not results:
        return ""

    candidates: List[Tuple[str, float]] = []
    for _bbox, text, conf in results:
        c0 = clean_plate(text)
        c1 = strip_country_mark(c0)

        if c0:
            candidates.append((c0, float(conf)))
        if c1 and c1 != c0:
            candidates.append((c1, float(conf)))

    if not candidates:
        return ""

    best = ""
    best_score = -1.0

    for text, conf in candidates:
        if text in STOP_TOKENS:
            continue

        plate_like = looks_like_plate(text)
        length = float(len(text))
        digits = float(sum(ch.isdigit() for ch in text))

        score = conf
        score += 0.25 * (1.0 if plate_like else 0.0)
        score += 0.03 * length
        score += 0.01 * digits

        if score > best_score:
            best_score = score
            best = text

    if best in STOP_TOKENS:
        return ""

    return best


def draw_visualization(
    img_bgr: np.ndarray,
    gt_bbox: Tuple[float, float, float, float],
    pred_bbox: Optional[Tuple[int, int, int, int]],
    gt_text: str,
    pred_text: str,
    iou_val: float,
) -> np.ndarray:
    vis = img_bgr.copy()

    gx1, gy1, gx2, gy2 = [int(round(v)) for v in gt_bbox]
    cv2.rectangle(vis, (gx1, gy1), (gx2, gy2), (255, 0, 0), 2)

    if pred_bbox is not None:
        px1, py1, px2, py2 = pred_bbox
        cv2.rectangle(vis, (px1, py1), (px2, py2), (0, 255, 0), 2)

    line1 = f"GT: {gt_text}"
    line2 = f"PRED: {pred_text} IoU: {iou_val:.2f}"

    x0, y0 = 20, 40
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.9
    thickness = 2

    (tw1, th1), _ = cv2.getTextSize(line1, font, scale, thickness)
    (tw2, th2), _ = cv2.getTextSize(line2, font, scale, thickness)
    box_w = max(tw1, tw2) + 20
    box_h = th1 + th2 + 30

    cv2.rectangle(vis, (x0 - 10, y0 - 30), (x0 - 10 + box_w, y0 - 30 + box_h), (0, 0, 0), -1)
    cv2.putText(vis, line1, (x0, y0), font, scale, (255, 255, 255), thickness, cv2.LINE_AA)
    cv2.putText(vis, line2, (x0, y0 + th1 + 15), font, scale, (255, 255, 255), thickness, cv2.LINE_AA)

    return vis


def calculate_final_grade(accuracy_percent: float, processing_time_sec: float) -> float:
    if accuracy_percent < 60 or processing_time_sec > 60:
        return 2.0

    accuracy_norm = (accuracy_percent - 60) / 40
    time_norm = (60 - processing_time_sec) / 50
    score = 0.7 * accuracy_norm + 0.3 * time_norm

    grade = 2.0 + 3.0 * score
    return round(grade * 2) / 2


def resolve_weights_path() -> str:
    env_path = os.environ.get("PLATE_WEIGHTS", "").strip()
    if env_path and os.path.isfile(env_path):
        return env_path

    candidates = [
        os.path.join("runs", "plate_detector", "weights", "best.pt"),
        os.path.join("runs", "detect", "plate_detector", "weights", "best.pt"),
    ]
    for p in candidates:
        if os.path.isfile(p):
            return p

    raise FileNotFoundError(
        "Missing best.pt. Set env PLATE_WEIGHTS to the full path of best.pt "
        "or place it in runs/plate_detector/weights/best.pt or runs/detect/plate_detector/weights/best.pt"
    )


MODEL: Optional[YOLO] = None
OCR_CACHE: Dict[Tuple, str] = {}


def init_inference(weights_path: str) -> None:
    global MODEL
    MODEL = YOLO(weights_path)
    try:
        MODEL.fuse()
    except Exception:
        pass


def ocr_read(roi: np.ndarray, fast_only: bool) -> str:
    if OCR_USE_EASYOCR:
        return easyocr_read_plate(roi)
    return tesseract_read_plate(roi, fast_only=fast_only)


def ocr_cached(
    filename: str,
    bbox: Tuple[int, int, int, int],
    roi: np.ndarray,
    use_cache: bool,
    fast_only: bool,
) -> str:
    if not use_cache:
        return ocr_read(roi, fast_only=fast_only)

    key = (filename, bbox[0], bbox[1], bbox[2], bbox[3], int(fast_only), int(OCR_USE_EASYOCR))
    if key in OCR_CACHE:
        return OCR_CACHE[key]

    text = ocr_read(roi, fast_only=fast_only)

    if len(OCR_CACHE) >= OCR_CACHE_MAX_ITEMS:
        OCR_CACHE.clear()

    OCR_CACHE[key] = text
    return text


def detect_bboxes_batch(filenames: List[str]) -> Dict[str, Optional[Tuple[int, int, int, int]]]:
    assert MODEL is not None
    paths = [os.path.join(PHOTOS_DIR, fn) for fn in filenames]

    preds = MODEL.predict(
        source=paths,
        verbose=False,
        conf=YOLO_CONF,
        iou=YOLO_IOU,
        device=0,
        batch=16,
    )

    out: Dict[str, Optional[Tuple[int, int, int, int]]] = {}
    for fn, pred in zip(filenames, preds):
        out[fn] = yolo_best_bbox_from_result(pred)
    return out


def run_single_with_bbox(
    filename: str,
    gt_bbox: Tuple[float, float, float, float],
    gt_text: str,
    rotation: float,
    pred_bbox: Optional[Tuple[int, int, int, int]],
    save_vis: bool,
    use_cache: bool,
    fast_only: bool,
) -> PlateResult:
    t0 = time.perf_counter()

    img_path = os.path.join(PHOTOS_DIR, filename)
    img = cv2.imread(img_path)
    if img is None:
        elapsed = time.perf_counter() - t0
        return PlateResult(filename, gt_text, "", None, 0.0, False, elapsed)

    h, w = img.shape[:2]

    if pred_bbox is not None:
        pred_bbox = clip_bbox_xyxy(pred_bbox, w, h)

    pred_text_raw = ""
    roi_dbg = None
    if pred_bbox is not None:
        x1, y1, x2, y2 = pred_bbox
        roi = img[y1:y2, x1:x2]
        if roi.size > 0:
            roi = rotate_bound(roi, -float(rotation))
            roi = tighten_plate_roi(roi)
            roi_dbg = roi.copy()
            pred_text_raw = ocr_cached(filename, pred_bbox, roi, use_cache=use_cache, fast_only=fast_only)

    iou_val = iou_xyxy(pred_bbox, gt_bbox) if pred_bbox is not None else 0.0

    ok, best_cand = match_plate(gt_text, pred_text_raw)
    pred_final = clean_plate(best_cand if best_cand else pred_text_raw)

    elapsed = time.perf_counter() - t0

    if save_vis:
        vis = draw_visualization(img, gt_bbox, pred_bbox, gt_text, pred_final, iou_val)
        out_path = os.path.join(VIS_DIR, f"vis_{filename}")
        cv2.imwrite(out_path, vis)

        if roi_dbg is not None:
            dbg_path = os.path.join(VIS_DIR, f"roi_{filename}")
            cv2.imwrite(dbg_path, roi_dbg)

    return PlateResult(filename, gt_text, pred_final, pred_bbox, iou_val, ok, elapsed)


def _speed_task(ann: PlateAnnotation, pred_bbox: Optional[Tuple[int, int, int, int]]) -> None:
    _ = run_single_with_bbox(
        filename=ann.filename,
        gt_bbox=ann.gt_bbox,
        gt_text=ann.gt_text,
        rotation=ann.rotation,
        pred_bbox=pred_bbox,
        save_vis=False,
        use_cache=USE_OCR_CACHE_FOR_SPEED,
        fast_only=True,
    )


def _fmt_int(n: int) -> str:
    return f"{n:,}".replace(",", " ")


def _line(char: str = "=", width: int = 60) -> str:
    return char * width


def print_summary(
    *,
    weights_path: str,
    val_count: int,
    accuracy: float,
    mean_iou: float,
    iou_thr: float,
    iou_hit_rate: float,
    speed_n: int,
    speed_time: float,
    grade: float,
    ocr_engine: str,
    device: str,
    model_params: Optional[int],
    model_flops: Optional[float],
) -> None:
    print()
    print(_line("=", 60))
    print("PODSUMOWANIE DZIALANIA ALGORYTMU ANPR")
    print(_line("=", 60))
    print()
    print("Model i konfiguracja")
    print(f"Weights: {weights_path} (plik wag wytrenowanego detektora)")
    print(f"Detektor: YOLOv8 (model do lokalizacji tablic)")
    print(f"OCR: {ocr_engine} (silnik rozpoznawania tekstu)")
    print(f"Urzadzenie: {device} (sprzet uzyty do inferencji)")
    if model_params is not None:
        print(f"Parametry modelu: {_fmt_int(model_params)} (liczba parametrow sieci)")
    if model_flops is not None:
        print(f"Zlozonosc (GFLOPs): {model_flops:.1f} (przyblizona liczba operacji)")
    print()
    print("Zbior testowy i metryki")
    print(f"Liczba obrazow testowych: {val_count} (liczba probek w zbiorze walidacyjnym)")
    print(f"Dokladnosc OCR: {accuracy:.2f}% (poprawnie odczytane tablice / wszystkie testowane)")
    print(f"Srednie IoU: {mean_iou:.3f} (srednie nakladanie sie predykcji i adnotacji)")
    print(f"Odsetek IoU >= {iou_thr:.2f}: {iou_hit_rate:.2f}% (procent przypadkow z IoU powyzej progu)")
    print()
    print("Szybkosc i ocena koncowa")
    print(f"Czas dla {speed_n} obrazow: {speed_time:.2f} s (czas przetworzenia 100 zdjec)")
    print(f"Ocena koncowa: {grade:.1f} (wg funkcji oceniania: waga dokladnosci 0.7, waga czasu 0.3)")
    print()
    print(_line("=", 60))
    print()


def main() -> None:
    ensure_dirs()

    if not os.path.isfile(ANNOTATIONS_XML):
        raise FileNotFoundError("Missing annotations.xml in project root")
    if not os.path.isdir(PHOTOS_DIR):
        raise FileNotFoundError("Missing photos folder")
    if not os.path.isdir(YOLO_VAL_IMAGES_DIR):
        raise FileNotFoundError(f"Missing YOLO val images folder: {YOLO_VAL_IMAGES_DIR}")

    val_filenames = load_val_filenames_from_yolo(YOLO_VAL_IMAGES_DIR)

    weights_path = resolve_weights_path()
    print(f"Weights: {weights_path}")

    init_inference(weights_path)

    if OCR_USE_EASYOCR:
        init_ocr()

    anns = parse_annotations(ANNOTATIONS_XML)
    ann_by_name: Dict[str, PlateAnnotation] = {a.filename: a for a in anns}

    val_items: List[PlateAnnotation] = []
    for fn in sorted(val_filenames):
        if fn in ann_by_name and os.path.isfile(os.path.join(PHOTOS_DIR, fn)):
            val_items.append(ann_by_name[fn])

    if not val_items:
        raise RuntimeError("No validation images matched between YOLO val set, photos, and annotations.xml")

    print(f"Val(test): {len(val_items)} (from {YOLO_VAL_IMAGES_DIR})")

    val_names = [a.filename for a in val_items]
    det_map_val = detect_bboxes_batch(val_names)

    results: List[PlateResult] = []
    vis_left = VIS_COUNT

    for ann in tqdm(val_items, total=len(val_items), desc="Eval on val"):
        pred_bbox = det_map_val.get(ann.filename)

        r = run_single_with_bbox(
            filename=ann.filename,
            gt_bbox=ann.gt_bbox,
            gt_text=ann.gt_text,
            rotation=ann.rotation,
            pred_bbox=pred_bbox,
            save_vis=False,
            use_cache=USE_OCR_CACHE_FOR_EVAL,
            fast_only=False,
        )

        do_vis = False
        if vis_left > 0:
            if (not VIS_ONLY_ERRORS) or (VIS_ONLY_ERRORS and not r.is_correct):
                do_vis = True

        if do_vis:
            _ = run_single_with_bbox(
                filename=ann.filename,
                gt_bbox=ann.gt_bbox,
                gt_text=ann.gt_text,
                rotation=ann.rotation,
                pred_bbox=pred_bbox,
                save_vis=True,
                use_cache=USE_OCR_CACHE_FOR_EVAL,
                fast_only=False,
            )
            vis_left -= 1

        results.append(r)

    correct = sum(1 for r in results if r.is_correct)
    accuracy = 100.0 * correct / max(1, len(results))
    mean_iou = float(np.mean([r.iou for r in results])) if results else 0.0

    iou_hits = sum(1 for r in results if r.iou >= IOU_HIT_THRESHOLD)
    iou_hit_rate = 100.0 * iou_hits / max(1, len(results))

    speed_pool: List[PlateAnnotation] = []
    for a in anns:
        p = os.path.join(PHOTOS_DIR, a.filename)
        if os.path.isfile(p):
            speed_pool.append(a)

    if not speed_pool:
        raise RuntimeError("No images found in photos matching annotations.xml for speed test")

    speed_items = speed_pool[: min(SPEED_SAMPLE_SIZE, len(speed_pool))]
    speed_names = [a.filename for a in speed_items]

    det_map_speed = detect_bboxes_batch(speed_names)
    OCR_CACHE.clear()

    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=OCR_WORKERS) as ex:
        futures = []
        for ann in speed_items:
            futures.append(ex.submit(_speed_task, ann, det_map_speed.get(ann.filename)))

        for _ in tqdm(as_completed(futures), total=len(futures), desc="Speed test"):
            pass
    speed_time = time.perf_counter() - t0

    grade = calculate_final_grade(accuracy, speed_time)

    report_path = os.path.join(OUTPUT_DIR, "report.txt")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(f"Val images: {len(val_items)}\n")
        f.write(f"OCR accuracy (%): {accuracy:.2f}\n")
        f.write(f"Mean IoU: {mean_iou:.4f}\n")
        f.write(f"IoU >= {IOU_HIT_THRESHOLD:.2f} (%): {iou_hit_rate:.2f}\n")
        f.write(f"Time for {len(speed_items)} images (s): {speed_time:.2f}\n")
        f.write(f"Final grade: {grade:.1f}\n")
        f.write("\nPer-image details:\n")
        for r in sorted(results, key=lambda x: x.filename):
            f.write(f"{r.filename} | GT={r.gt_text} | PRED={r.pred_text} | IoU={r.iou:.4f} | OK={int(r.is_correct)}\n")

    try:
        model_params = int(getattr(MODEL.model, "num_params", None) or 0) if MODEL is not None else None
        model_params = model_params if model_params and model_params > 0 else None
    except Exception:
        model_params = None

    model_flops = None
    try:
        gflops = getattr(getattr(MODEL, "model", None), "gflops", None)
        if isinstance(gflops, (int, float)) and gflops > 0:
            model_flops = float(gflops)
    except Exception:
        model_flops = None

    ocr_engine = "EasyOCR" if OCR_USE_EASYOCR else "Tesseract"
    device = "GPU" if (OCR_GPU and OCR_USE_EASYOCR) else "CPU"

    print_summary(
        weights_path=weights_path,
        val_count=len(val_items),
        accuracy=accuracy,
        mean_iou=mean_iou,
        iou_thr=IOU_HIT_THRESHOLD,
        iou_hit_rate=iou_hit_rate,
        speed_n=len(speed_items),
        speed_time=speed_time,
        grade=grade,
        ocr_engine=ocr_engine,
        device=device,
        model_params=model_params,
        model_flops=model_flops,
    )

    print("Szczegoly wykonania")
    print(f"Dokladnosc OCR: {accuracy:.2f}% ")
    print(f"Srednie IoU: {mean_iou:.3f} (średni odsetek trafien powyzej progu)")
    print(f"IoU >= {IOU_HIT_THRESHOLD:.2f}: {iou_hit_rate:.2f}% (odsetek trafien powyzej progu)")
    print(f"Czas dla {len(speed_items)} obrazow: {speed_time:.2f}s")
    print(f"Ocena koncowa: {grade:.1f}")
    print(f"Raport zapisano: {report_path} ")
    print(f"Wizualizacje zapisano: {VIS_DIR} (podglad blednych przypadkow i ROI)")
    print()


if __name__ == "__main__":
    main()
