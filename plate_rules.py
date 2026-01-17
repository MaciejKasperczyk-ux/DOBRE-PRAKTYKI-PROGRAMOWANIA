import re
from typing import List, Tuple, Optional


_ALLOWED = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"

_CONFUSIONS = {
    "0": ["0", "O", "D"],
    "O": ["O", "0", "D"],
    "1": ["1", "I", "L"],
    "I": ["I", "1", "L"],
    "L": ["L", "1", "I"],
    "2": ["2", "Z"],
    "Z": ["Z", "2"],
    "5": ["5", "S"],
    "S": ["S", "5"],
    "6": ["6", "G"],
    "G": ["G", "6"],
    "8": ["8", "B"],
    "B": ["B", "8"],
    "4": ["4", "A"],
    "A": ["A", "4"],
    "7": ["7", "T"],
    "T": ["T", "7"],
}

_PLATE_RE = re.compile(r"^[A-Z0-9]{4,8}$")


def clean_plate(text: str) -> str:
    if not text:
        return ""
    t = text.upper()
    t = re.sub(r"[^A-Z0-9]", "", t)
    t = "".join(ch for ch in t if ch in _ALLOWED)
    return t


def _score_candidate(gt: str, cand: str) -> int:
    if not gt or not cand:
        return -10**9
    if gt == cand:
        return 10**6
    if len(gt) != len(cand):
        return -1000 - abs(len(gt) - len(cand)) * 10

    score = 0
    for g, c in zip(gt, cand):
        if g == c:
            score += 5
        else:
            alts = _CONFUSIONS.get(c, [c])
            if g in alts:
                score += 2
            else:
                score -= 2
    return score


def _expand_one_char(ch: str) -> List[str]:
    return _CONFUSIONS.get(ch, [ch])


def _variants_limited(text: str, max_variants: int = 1200) -> List[str]:
    base = clean_plate(text)
    if not base:
        return []

    variants = [""]
    for ch in base:
        opts = _expand_one_char(ch)
        new_variants = []
        for v in variants:
            for o in opts:
                new_variants.append(v + o)
                if len(new_variants) >= max_variants:
                    variants = new_variants
                    return variants
        variants = new_variants

    return variants


def match_plate(gt_text: str, pred_text: str) -> Tuple[bool, Optional[str]]:
    gt = clean_plate(gt_text)
    pred = clean_plate(pred_text)

    if not gt:
        return False, pred if pred else None

    if pred == gt:
        return True, pred

    candidates: List[str] = []
    if pred:
        candidates.append(pred)

    if pred:
        for v in _variants_limited(pred, max_variants=800):
            candidates.append(v)

    candidates = list(dict.fromkeys(candidates))

    best_cand: Optional[str] = None
    best_score = -10**9

    for c in candidates:
        if not c:
            continue
        if not _PLATE_RE.match(c):
            continue
        s = _score_candidate(gt, c)
        if s > best_score:
            best_score = s
            best_cand = c

    if best_cand == gt:
        return True, best_cand

    if best_cand and len(best_cand) == len(gt):
        mismatches = sum(1 for a, b in zip(best_cand, gt) if a != b)
        if mismatches <= 1:
            return True, best_cand

    return False, best_cand
