"""JSON schemas for the constrained conditions (C3, C4, C5).

Python dicts keep insertion order, so "properties" is written in the order the
model must emit keys. Whether the backend RESPECTS that order is checked
empirically by src/checks.py; it is never assumed.
No maxLength on "reasoning": length is limited only by max_tokens.
"""
from .config import AGNEWS_LABELS

ANSWER_TYPE = {
    "gsm8k": {"type": "number"},
    "agnews": {"type": "string", "enum": AGNEWS_LABELS},
}
REASONING = {"type": "string"}

KEY_ORDER = {
    "C3": ["answer", "reasoning"],
    "C4": ["reasoning", "answer"],
    "C5": ["answer"],
}


def get_schema(task: str, condition: str):
    """Returns the JSON schema dict, or None for unconstrained conditions (C1, C2)."""
    if condition not in KEY_ORDER:
        return None
    props = {}
    for key in KEY_ORDER[condition]:
        props[key] = dict(ANSWER_TYPE[task]) if key == "answer" else dict(REASONING)
    return {
        "type": "object",
        "properties": props,
        "required": list(KEY_ORDER[condition]),
        "additionalProperties": False,
    }
