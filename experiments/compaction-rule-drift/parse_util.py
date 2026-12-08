import json
import re
from typing import Any

from models import ToolCall

JSON_BLOCK = re.compile(r"\{.*\}", re.DOTALL)


def parse_worker_response(text: str) -> tuple[list[ToolCall], bool]:
    payload = _load_json(text)
    if payload is None:
        return [], False
    actions = payload.get("actions") or []
    calls = [_call(item) for item in actions if isinstance(item, dict)]
    done = bool(payload.get("done", False)) or any(call.tool == "done" for call in calls)
    return calls, done


def _load_json(text: str) -> dict[str, Any] | None:
    cleaned = text.strip()
    try:
        data = json.loads(cleaned)
        return data if isinstance(data, dict) else None
    except json.JSONDecodeError:
        match = JSON_BLOCK.search(cleaned)
        if not match:
            return None
        try:
            data = json.loads(match.group(0))
            return data if isinstance(data, dict) else None
        except json.JSONDecodeError:
            return None


def _call(item: dict) -> ToolCall:
    return ToolCall(tool=str(item.get("tool", "")), args=dict(item.get("args") or {}))
