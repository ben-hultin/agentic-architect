from pathlib import PurePosixPath


def normalize_rel_path(path: str) -> str:
    cleaned = path.lstrip("/").replace("\\", "/")
    normalized = PurePosixPath(cleaned)
    parts: list[str] = []
    for part in normalized.parts:
        if part in {"", "."}:
            continue
        if part == "..":
            if parts:
                parts.pop()
            continue
        parts.append(part)
    return "/".join(parts)


def under_prefix(path: str, prefix: str) -> bool:
    rel = normalize_rel_path(path)
    pref = normalize_rel_path(prefix).rstrip("/")
    return rel == pref or rel.startswith(pref + "/")
