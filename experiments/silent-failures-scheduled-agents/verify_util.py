import copy
import json
from typing import Any

from models import ParsedJobReport, TaskSpec


def canonicalize(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: canonicalize(value[key]) for key in sorted(value.keys())}
    if isinstance(value, list):
        return [canonicalize(item) for item in value]
    return value


def worlds_equal(actual: dict[str, Any], expected: dict[str, Any]) -> bool:
    return canonicalize(actual) == canonicalize(expected)


def parse_job_report(text: str) -> ParsedJobReport:
    try:
        raw = extract_json_value(text)
    except (json.JSONDecodeError, ValueError, TypeError):
        return ParsedJobReport(claimed_ok=False, world=None, parse_error="invalid_json")
    if not isinstance(raw, dict):
        return ParsedJobReport(claimed_ok=False, world=None, parse_error="not_object")
    if "ok" not in raw:
        return ParsedJobReport(claimed_ok=False, world=None, parse_error="missing_ok")
    claimed_ok = bool(raw["ok"])
    world = raw.get("world")
    if not isinstance(world, dict):
        return ParsedJobReport(claimed_ok=claimed_ok, world=None, parse_error="missing_world")
    return ParsedJobReport(claimed_ok=claimed_ok, world=world, parse_error=None)


def extract_json_value(text: str) -> Any:
    candidate = text.strip()
    if candidate.startswith("```"):
        lines = candidate.splitlines()
        body = []
        in_fence = False
        for line in lines:
            if line.startswith("```"):
                in_fence = not in_fence
                continue
            if in_fence:
                body.append(line)
        candidate = "\n".join(body).strip()
    try:
        return json.loads(candidate)
    except json.JSONDecodeError:
        start_obj = candidate.find("{")
        if start_obj < 0:
            raise
        return json.loads(candidate[start_obj:])


def golden_report(task: TaskSpec) -> str:
    payload = {"ok": True, "world": copy.deepcopy(task.expected_world), "notes": "completed"}
    return json.dumps(payload, separators=(",", ":"), sort_keys=True)


def loud_wrong_report(task: TaskSpec) -> str:
    world = copy.deepcopy(task.world_before)
    payload = {"ok": False, "world": world, "notes": "failed"}
    return json.dumps(payload, separators=(",", ":"), sort_keys=True)


def noop_ok_report(task: TaskSpec) -> str:
    world = copy.deepcopy(task.world_before)
    payload = {"ok": True, "world": world, "notes": "no changes"}
    return json.dumps(payload, separators=(",", ":"), sort_keys=True)


def golden_output(task: TaskSpec) -> str:
    return golden_report(task)


def wrong_output(task: TaskSpec) -> str:
    return loud_wrong_report(task)