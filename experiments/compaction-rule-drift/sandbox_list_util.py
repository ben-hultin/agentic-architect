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
    shown, extra = _capped(paths)
    return f"File not found; available files: [{', '.join(shown)}{extra}]"


def format_file_listing(root: Path) -> str:
    paths = list_rel_files(root)
    shown, extra = _capped(paths)
    listing = "\n".join(shown)
    if extra:
        return f"{listing}\n{extra.lstrip(', ')}"
    return listing


def _capped(paths: list[str]) -> tuple[list[str], str]:
    shown = paths[:MANIFEST_CAP]
    if len(paths) <= MANIFEST_CAP:
        return shown, ""
    return shown, f", ... (+{len(paths) - MANIFEST_CAP} more)"


def _listed_file(path: Path) -> bool:
    if not path.is_file():
        return False
    if "__pycache__" in path.parts:
        return False
    return path.suffix not in {".pyc", ".pyo"}
