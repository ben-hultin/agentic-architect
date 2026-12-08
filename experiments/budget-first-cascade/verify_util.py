import json

from models import TaskSpec
from verify_python_golden_util import golden_python_fenced
from verify_python_util import python_failure
from verify_text_util import clip_got, extract_json_value, normalize_text


def verify_failure(task: TaskSpec, output: str) -> str | None:
    if task.verifier == "exact":
        return _exact_failure(task, output)
    if task.verifier == "json":
        return _json_failure(task, output)
    if task.verifier == "set":
        return _set_failure(task, output)
    if task.verifier == "python":
        return python_failure(task, output)
    raise ValueError(f"unknown verifier: {task.verifier}")


def verify_output(task: TaskSpec, output: str) -> bool:
    return verify_failure(task, output) is None


def golden_output(task: TaskSpec) -> str:
    if task.verifier == "exact":
        return str(task.expected)
    if task.verifier in {"json", "set"}:
        return json.dumps(task.expected)
    if task.verifier == "python":
        if not task.python_function:
            raise ValueError("python_function is required")
        return golden_python_fenced(task.python_function)
    raise ValueError(f"unknown verifier: {task.verifier}")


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


def _exact_failure(task: TaskSpec, output: str) -> str | None:
    if normalize_text(output) == normalize_text(str(task.expected)):
        return None
    return f'exact mismatch: got "{clip_got(output)}"'


def _json_failure(task: TaskSpec, output: str) -> str | None:
    try:
        parsed = extract_json_value(output)
    except (json.JSONDecodeError, ValueError) as exc:
        return f"json error: {exc}"
    if parsed == task.expected:
        return None
    return f"json mismatch: got {json.dumps(parsed, ensure_ascii=True)}"


def _set_failure(task: TaskSpec, output: str) -> str | None:
    try:
        parsed = extract_json_value(output)
        parsed_set = set(parsed)
    except (json.JSONDecodeError, TypeError, ValueError) as exc:
        return f"set error: {exc}"
    if parsed_set == set(task.expected):
        return None
    return f"set mismatch: got {json.dumps(parsed, ensure_ascii=True)}"
