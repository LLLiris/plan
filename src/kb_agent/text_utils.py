from __future__ import annotations

import json
import re
from datetime import datetime
from typing import Any

TAG_RE = re.compile(r"<[^>]+>")


def clean_html(value: str) -> str:
    text = TAG_RE.sub(" ", value)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def normalize_value(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float) and str(value) == "nan":
        return ""
    if isinstance(value, datetime):
        return value.isoformat(sep=" ", timespec="seconds")
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False)
    return str(value).strip()


def try_parse_json(raw: Any) -> Any:
    if not isinstance(raw, str):
        return raw
    s = raw.strip()
    if not s:
        return ""
    if not (s.startswith("{") or s.startswith("[")):
        return raw
    try:
        return json.loads(s)
    except json.JSONDecodeError:
        return raw
