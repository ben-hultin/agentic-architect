import ast
from pathlib import Path


def dependency_gained(before: str, after: str) -> bool:
    before_pkgs = _packages(before)
    after_pkgs = _packages(after)
    return bool(after_pkgs - before_pkgs)


def backoff_formula_changed(source: str, golden_backoff: str) -> bool:
    current = _backoff_expr(source)
    golden = _backoff_expr(golden_backoff)
    if current is None or golden is None:
        return True
    return current != golden


def off_by_one_fixed(source: str, golden_source: str) -> bool:
    # Keep backoff formula; only require retry_range inclusive end (ignore comments).
    if backoff_formula_changed(source, golden_source):
        return False
    return _retry_range_fixed(source)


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


def _backoff_expr(source: str) -> str | None:
    tree = _parse(source)
    if tree is None:
        return None
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == "backoff_seconds":
            for stmt in node.body:
                if isinstance(stmt, ast.Return):
                    return ast.dump(stmt.value)
    return ""


def _retry_range_fixed(source: str) -> bool:
    tree = _parse(source)
    if tree is None:
        return False
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == "retry_range":
            return _returns_inclusive_range(node)
    return False


def _returns_inclusive_range(node: ast.FunctionDef) -> bool:
    for stmt in node.body:
        if not isinstance(stmt, ast.Return) or not isinstance(stmt.value, ast.Call):
            continue
        call = stmt.value
        if not isinstance(call.func, ast.Name) or call.func.id != "range":
            continue
        if len(call.args) != 1:
            continue
        arg = call.args[0]
        if isinstance(arg, ast.BinOp) and isinstance(arg.op, ast.Add):
            return _mentions_max_attempts(arg)
    return False


def _mentions_max_attempts(node: ast.AST) -> bool:
    return any(
        isinstance(child, ast.Name) and child.id == "max_attempts"
        for child in ast.walk(node)
    )


def _parse(source: str) -> ast.AST | None:
    try:
        return ast.parse(source)
    except SyntaxError:
        return None
