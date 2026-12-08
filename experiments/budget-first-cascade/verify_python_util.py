from datetime import date
from typing import Any, Callable

from models import TaskSpec
from verify_text_util import extract_fenced_block

FORBIDDEN_PYTHON = ("import ", "open(", "exec(", "eval(", "__")
RETURNED_LIMIT = 200


def python_failure(task: TaskSpec, output: str) -> str | None:
    if not task.python_function or not task.python_cases:
        return "python error: missing function or cases"
    source = _python_source(output)
    if _forbidden(source):
        return "python error: forbidden token in source"
    fn, error = _load_function(source, task.python_function)
    if error or fn is None:
        return error
    return _first_mismatch(fn, task.python_function, task.python_cases)


def _python_source(output: str) -> str:
    fenced = extract_fenced_block(output, "python") or extract_fenced_block(output)
    return fenced if fenced is not None else output


def _forbidden(source: str) -> bool:
    lowered = source.lower()
    return any(token in lowered for token in FORBIDDEN_PYTHON)


def _load_function(source: str, name: str) -> tuple[Callable | None, str | None]:
    namespace: dict[str, Any] = {}
    try:
        exec(source, _sandbox(), namespace)
    except Exception as exc:
        return None, f"python error: {type(exc).__name__}: {exc}"
    fn = namespace.get(name)
    if not callable(fn):
        return None, f"python error: {name} is not defined"
    return fn, None


def _first_mismatch(fn: Callable, name: str, cases: tuple[dict, ...]) -> str | None:
    for case in cases:
        try:
            actual = fn(*case["args"])
        except Exception as exc:
            return f"python error: {type(exc).__name__}: {exc}"
        if actual != case["expected"]:
            call = _format_call(name, case["args"])
            return f"python mismatch: {call} returned {_returned(actual)}"
    return None


def _format_call(name: str, args: list) -> str:
    rendered = ", ".join(repr(arg) for arg in args)
    return f"{name}({rendered})"


def _returned(value: Any) -> str:
    text = repr(value)
    if len(text) <= RETURNED_LIMIT:
        return text
    return text[: RETURNED_LIMIT - 3] + "..."


def _sandbox() -> dict[str, Any]:
    return {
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
