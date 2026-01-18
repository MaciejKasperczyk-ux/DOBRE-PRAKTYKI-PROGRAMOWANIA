import json
import os
import re
import subprocess
import sys
from typing import Any, Dict, Optional

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
EVALUATE_PY = os.path.join(ROOT_DIR, "evaluate.py")
OUTPUT_REPORT = os.path.join(ROOT_DIR, "outputs", "report.txt")

RE_FLOAT = r"([0-9]+(?:\.[0-9]+)?)"


def _run(cmd: list[str], cwd: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        cmd,
        cwd=cwd,
        capture_output=True,
        text=True,
        shell=False,
    )


def _parse_stdout(stdout: str) -> Dict[str, Any]:
    def find(pattern: str) -> Optional[float]:
        m = re.search(pattern, stdout)
        if not m:
            return None
        return float(m.group(1))

    def find_int(pattern: str) -> Optional[int]:
        m = re.search(pattern, stdout)
        if not m:
            return None
        return int(m.group(1))

    return {
        "val_images": find_int(r"Val\(test\):\s*([0-9]+)"),
        "accuracy_percent": find(r"OCR accuracy:\s*" + RE_FLOAT + r"%"),
        "mean_iou": find(r"Mean IoU:\s*" + RE_FLOAT),
        "iou_hit_rate_percent": find(r"IoU\s*>=\s*" + RE_FLOAT + r":\s*" + RE_FLOAT + r"%") and float(re.search(r"IoU\s*>=\s*" + RE_FLOAT + r":\s*(" + RE_FLOAT + r")%", stdout).group(2)),
        "speed_time_sec": find(r"Time for 100 images:\s*" + RE_FLOAT + r"s"),
        "final_grade": find(r"Final grade:\s*" + RE_FLOAT),
    }


def run_evaluate(limit: Optional[int] = None) -> Dict[str, Any]:
    if not os.path.isfile(EVALUATE_PY):
        raise FileNotFoundError(f"Missing evaluate.py at: {EVALUATE_PY}")

    cmd = [sys.executable, EVALUATE_PY]
    if limit is not None:
        cmd += ["--limit", str(int(limit))]

    p = _run(cmd, cwd=ROOT_DIR)

    if p.returncode != 0:
        raise RuntimeError(f"evaluate.py failed\nSTDOUT:\n{p.stdout}\nSTDERR:\n{p.stderr}")

    parsed = _parse_stdout(p.stdout)

    return {
        "ok": True,
        "parsed": parsed,
        "stdout": p.stdout,
        "stderr": p.stderr,
        "report_path": OUTPUT_REPORT if os.path.isfile(OUTPUT_REPORT) else None,
    }
