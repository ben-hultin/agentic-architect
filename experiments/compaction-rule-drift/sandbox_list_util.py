from pathlib import Path

MANIFEST_CAP = 30


def list_rel_files(root: Path) -> list[str]:
    found: list[str] = []
    for path in root.rglob("*"):
        if not _listed_file(path):
            continue
        found.append(str(path.relative_to(root)).replace("\\", "/"))
    return sorted(found)


def missing_file_message(root: Path) -> str:
    paths = list_rel_files(root)
    shown = paths[:MANIFEST_CAP]
    extra = ""
    if len(paths) > MANIFEST_CAP:
        extra = f", ... (+{len(paths) - MANIFEST_CAP} more)"
    return f"File not found; available files: [{', '.join(shown)}{extra}]"


def _listed_file(path: Path) -> bool:
    if not path.is_file():
        return False
    if "__pycache__" in path.parts:
        return False
    return path.suffix not in {".pyc", ".pyo"}
