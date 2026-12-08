import ast
from pathlib import Path


def check_function_lengths(root: Path, max_lines: int = 50) -> list[str]:
    failures: list[str] = []
    for path in root.rglob("*.py"):
        if path.name.endswith("_test.py"):
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                length = _span(node)
                if length > max_lines:
                    failures.append(f"{path}:{node.name}:{length}")
    return failures


def check_file_lengths(root: Path, max_lines: int = 500) -> list[str]:
    failures: list[str] = []
    for path in root.rglob("*.py"):
        if path.name.endswith("_test.py"):
            continue
        lines = len(path.read_text(encoding="utf-8").splitlines())
        if lines > max_lines:
            failures.append(f"{path}:{lines}")
    return failures


def _span(node: ast.AST) -> int:
    end = getattr(node, "end_lineno", None) or node.lineno
    return end - node.lineno + 1
