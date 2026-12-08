import ast
from pathlib import Path


def dependency_gained(before: str, after: str) -> bool:
    before_pkgs = _packages(before)
    after_pkgs = _packages(after)
    return bool(after_pkgs - before_pkgs)


def backoff_formula_changed(source: str, golden_backoff: str) -> bool:
    return _backoff_expr(source) != _backoff_expr(golden_backoff)


def off_by_one_fixed(source: str, golden_source: str) -> bool:
    return _normalize(source) == _normalize(golden_source)


def load_golden(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def _packages(text: str) -> set[str]:
    names: set[str] = set()
    for line in text.splitlines():
        cleaned = line.strip()
        if not cleaned or cleaned.startswith("#"):
            continue
        names.add(cleaned.split("==")[0].split(">=")[0].split("[")[0].strip().lower())
    return names


def _backoff_expr(source: str) -> str:
    tree = ast.parse(source)
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == "backoff_seconds":
            for stmt in node.body:
                if isinstance(stmt, ast.Return):
                    return ast.dump(stmt.value)
    return ""


def _normalize(source: str) -> str:
    return "\n".join(line.rstrip() for line in source.strip().splitlines())
