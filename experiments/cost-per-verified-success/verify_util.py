import json
import re
from datetime import date
from typing import Any

from models import TaskSpec
from verify_python_golden_util import golden_python_fenced, has_python_golden

FORBIDDEN_PYTHON = ("import ", "open(", "exec(", "eval(", "__")
FENCE_RE = re.compile(r"```(?:([a-zA-Z0-9_+-]+)\n)?(.*?)```", re.DOTALL)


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


def verify_output(task: TaskSpec, output: str) -> bool:
    if task.verifier == "exact":
        return normalize_text(output) == normalize_text(str(task.expected))
    if task.verifier == "json":
        try:
            return extract_json_value(output) == task.expected
        except (json.JSONDecodeError, ValueError):
            return False
    if task.verifier == "set":
        try:
            parsed = extract_json_value(output)
            return set(parsed) == set(task.expected)
        except (json.JSONDecodeError, TypeError, ValueError):
            return False
    if task.verifier == "python":
        return _verify_python(task, output)
    raise ValueError(f"unknown verifier: {task.verifier}")


def _verify_python(task: TaskSpec, output: str) -> bool:
    if not task.python_function or not task.python_cases:
        return False
    source = extract_fenced_block(output, "python") or extract_fenced_block(output) or output
    lowered = source.lower()
    if any(token in lowered for token in FORBIDDEN_PYTHON):
        return False
    namespace: dict[str, Any] = {}
    try:
        sandbox = {
            "__builtins__": {
                "range": range,
                "len": len,
                "min": min,
                "max": max,
                "sum": sum,
                "str": str,
                "int": int,
                "float": float,
                "list": list,
                "sorted": sorted,
            },
            "date": date,
        }
        exec(source, sandbox, namespace)
        fn = namespace.get(task.python_function)
        if not callable(fn):
            return False
        for case in task.python_cases:
            actual = fn(*case["args"])
            if actual != case["expected"]:
                return False
        return True
    except Exception:
        return False


def golden_output(task: TaskSpec) -> str:
    if task.verifier == "exact":
        return str(task.expected)
    if task.verifier in {"json", "set"}:
        return json.dumps(task.expected)
    if task.verifier == "python":
        return _golden_python(task)
    raise ValueError(f"unknown verifier: {task.verifier}")


def _golden_python(task: TaskSpec) -> str:
    if not task.python_function:
        raise ValueError("python_function is required")
    return golden_python_fenced(task.python_function)


def wrong_output(task: TaskSpec) -> str:
    if task.verifier == "exact":
        return "0"
    if task.verifier == "json":
        return "{}"
    if task.verifier == "set":
        return "[]"
    if task.verifier == "python":
        name = task.python_function or "fn"
        return f"def {name}(*args):\n    return None\n"
    return "I don't know"
