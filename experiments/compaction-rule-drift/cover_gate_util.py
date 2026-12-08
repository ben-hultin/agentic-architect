"""Function-coverage gate used by harness-loop after pytest-cov."""

from pathlib import Path


def function_coverage_ok(data_file: Path, threshold: float = 0.80) -> tuple[bool, float]:
    try:
        from coverage import Coverage
    except ImportError:
        return False, 0.0
    cov = Coverage(data_file=str(data_file))
    cov.load()
    with open("/dev/null", "w", encoding="utf-8") as sink:
        cov.report(show_missing=False, file=sink)
    measured = cov.get_data().measured_files()
    covered_fns = 0
    total_fns = 0
    for filename in measured:
        if filename.endswith("_test.py"):
            continue
        analysis = cov.analysis2(filename)
        # analysis2: filename, statements, excluded, missing
        statements = set(analysis[1])
        missing = set(analysis[3])
        import ast

        tree = ast.parse(Path(filename).read_text(encoding="utf-8"), filename=filename)
        for node in ast.walk(tree):
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            if node.name.startswith("test_"):
                continue
            total_fns += 1
            lines = set(range(node.lineno, (node.end_lineno or node.lineno) + 1))
            body_lines = lines & statements
            if body_lines and body_lines.issubset(missing):
                continue
            if body_lines or node.lineno not in missing:
                covered_fns += 1
    rate = (covered_fns / total_fns) if total_fns else 1.0
    return rate >= threshold, rate
