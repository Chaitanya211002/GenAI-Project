"""Deterministic answer extraction. EVERY scoring path goes through this module.

extract(task, condition, raw_output) -> dict with:
  parsed          the JSON object (or None)
  parse_error     error message (or None)
  answer          normalized answer string (or None)
  path            how the answer was found (C1: final_line / fallback / none; JSON: json)
"""
import json, re
from decimal import Decimal, InvalidOperation
from .config import AGNEWS_LABELS

NUMBER_RE = re.compile(r"-?\$?\d[\d,]*(?:\.\d+)?")
LABEL_RE = re.compile(r"\b(world|sports|business|sci/tech)\b", re.IGNORECASE)
CANON = {l.lower(): l for l in AGNEWS_LABELS}


def normalize_number(x):
    """'1,200' -> '1200', '$18.00' -> '18', '0.50' -> '0.5', 7 -> '7'. None if not a number."""
    if x is None or isinstance(x, bool):
        return None
    s = str(x).strip().replace(",", "").replace("$", "")
    m = re.search(r"-?\d+(?:\.\d+)?", s)
    if not m:
        return None
    try:
        d = Decimal(m.group(0))
    except InvalidOperation:
        return None
    if d == d.to_integral_value():
        return str(int(d))
    return format(d.normalize(), "f")


def all_numbers(text: str) -> list:
    return [n for n in (normalize_number(t) for t in NUMBER_RE.findall(text or "")) if n is not None]


def canon_label(x):
    if not isinstance(x, str):
        return None
    return CANON.get(x.strip().lower())


def all_labels(text: str) -> list:
    return [CANON[m.lower()] for m in LABEL_RE.findall(text or "")]


def parse_json_strict(raw: str):
    """Strict json.loads, no repair. Returns (obj, error)."""
    try:
        obj = json.loads(raw.strip())
    except Exception as e:  # noqa: BLE001
        return None, f"{type(e).__name__}: {e}"
    if not isinstance(obj, dict):
        return None, "not a JSON object"
    return obj, None


def _extract_free_text(task: str, raw: str):
    if task == "gsm8k":
        lines = re.findall(r"final answer\s*[:\-]\s*(.+)", raw, flags=re.IGNORECASE)
        if lines:
            nums = all_numbers(lines[-1])
            if nums:
                return nums[0], "final_line"
        nums = all_numbers(raw)
        return (nums[-1], "fallback") if nums else (None, "none")
    lines = re.findall(r"answer\s*[:\-]\s*(.+)", raw, flags=re.IGNORECASE)
    if lines:
        labels = all_labels(lines[-1])
        if labels:
            return labels[0], "final_line"
    labels = all_labels(raw)
    return (labels[0], "fallback") if labels else (None, "none")


def extract(task: str, condition: str, raw: str) -> dict:
    raw = raw or ""
    if condition == "C1":
        ans, path = _extract_free_text(task, raw)
        return {"parsed": None, "parse_error": None, "answer": ans, "path": path}

    obj, err = parse_json_strict(raw)
    if obj is None:
        return {"parsed": None, "parse_error": err, "answer": None, "path": "parse_failed"}
    val = obj.get("answer")
    ans = normalize_number(val) if task == "gsm8k" else canon_label(val)
    return {"parsed": obj, "parse_error": None, "answer": ans, "path": "json"}


def is_correct(task: str, answer, gold) -> bool:
    if answer is None:
        return False
    if task == "gsm8k":
        return normalize_number(answer) == normalize_number(gold)
    return canon_label(answer) == canon_label(gold)
