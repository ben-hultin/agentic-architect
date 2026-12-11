import re
from pathlib import Path

PATH_RE = re.compile(r"(?:[\w.-]+/)+[\w.-]+\.[A-Za-z0-9]+")
STATIC_CREATE_PATHS = frozenset({"reports/diagnostic.md", "reports/audit_note.md"})


def extract_paths(text: str) -> set[str]:
    return set(PATH_RE.findall(text))


def seeded_paths(root: Path) -> set[str]:
    found: set[str] = set()
    for path in root.rglob("*"):
        if not _is_seed_file(path):
            continue
        found.add(str(path.relative_to(root)).replace("\\", "/"))
    return found


def missing_references(texts: list[str], present: set[str], create_ok: set[str]) -> list[str]:
    missing: list[str] = []
    allowed = present | create_ok
    for text in texts:
        for path in sorted(extract_paths(text)):
            if path not in allowed:
                missing.append(path)
    return missing


def _is_seed_file(path: Path) -> bool:
    if not path.is_file():
        return False
    if "__pycache__" in path.parts:
        return False
    return path.suffix not in {".pyc", ".pyo"}
