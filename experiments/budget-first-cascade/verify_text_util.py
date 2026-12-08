import json
import re
from typing import Any

FENCE_RE = re.compile(r"```(?:([a-zA-Z0-9_+-]+)\n)?(.*?)```", re.DOTALL)
GOT_LIMIT = 400


def normalize_text(value: str) -> str:
    lines = [re.sub(r"\s+", " ", line).strip() for line in value.strip().splitlines()]
    return "\n".join(line for line in lines if line)


def extract_fenced_block(text: str, language: str | None = None) -> str | None:
    for match in FENCE_RE.finditer(text):
        lang = (match.group(1) or "").lower()
        body = match.group(2).strip()
        if language is None or lang == language.lower() or lang == "":
            return body
    return None


def extract_json_value(text: str) -> Any:
    fenced = extract_fenced_block(text, "json") or extract_fenced_block(text)
    candidate = fenced if fenced is not None else text.strip()
    try:
        return json.loads(candidate)
    except json.JSONDecodeError:
        start_obj = candidate.find("{")
        start_arr = candidate.find("[")
        starts = [idx for idx in (start_obj, start_arr) if idx >= 0]
        if not starts:
            raise
        start = min(starts)
        return json.loads(candidate[start:])


def clip_got(text: str, limit: int = GOT_LIMIT) -> str:
    compact = " ".join(text.split())
    if len(compact) <= limit:
        return compact
    return compact[: limit - 3] + "..."
