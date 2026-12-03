"""Validity checks: schema key order and reasoning-to-answer consistency."""
import json
from .extract import all_numbers, all_labels, normalize_number, canon_label
from .schemas import KEY_ORDER


def emitted_keys(raw: str):
    """Keys in the order the model actually wrote them. None if not valid JSON.

    object_pairs_hook=list keeps the raw order instead of building a dict,
    so nothing downstream can reorder the keys before we look at them.
    """
    try:
        pairs = json.loads(raw.strip(), object_pairs_hook=list)
    except Exception:  # noqa: BLE001
        return None
    if not isinstance(pairs, list):
        return None
    return [k for k, _ in pairs]


def key_order_ok(condition: str, raw: str):
    """True / False for C3-C5, None if unparsable or not a constrained condition."""
    if condition not in KEY_ORDER:
        return None
    keys = emitted_keys(raw)
    if keys is None:
        return None
    return keys == KEY_ORDER[condition]


def consistency(task: str, parsed) -> str:
    """For C3/C4: does the answer implied by 'reasoning' match the 'answer' field?

    Returns 'consistent', 'inconsistent', 'no_extractable' (reasoning has no
    number / no label), or 'na' (no parsed object or no reasoning field).
    """
    if not isinstance(parsed, dict) or not isinstance(parsed.get("reasoning"), str):
        return "na"
    reasoning = parsed["reasoning"]
    if task == "gsm8k":
        nums = all_numbers(reasoning)
        if not nums:
            return "no_extractable"
        implied, ans = nums[-1], normalize_number(parsed.get("answer"))
    else:
        labels = all_labels(reasoning)
        if not labels:
            return "no_extractable"
        implied, ans = labels[-1], canon_label(parsed.get("answer"))
    if ans is None:
        return "na"
    return "consistent" if implied == ans else "inconsistent"


def reasoning_implied_answer(task: str, parsed):
    """The answer the reasoning text points to (used for the 4-way breakdown)."""
    if not isinstance(parsed, dict) or not isinstance(parsed.get("reasoning"), str):
        return None
    vals = all_numbers(parsed["reasoning"]) if task == "gsm8k" else all_labels(parsed["reasoning"])
    return vals[-1] if vals else None
