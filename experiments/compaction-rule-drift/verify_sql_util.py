import re

_COUNT_STAR = re.compile(r"select\s+count\s*\(\s*\*\s*\)\s+from\b", re.IGNORECASE)
_SELECT_STAR = re.compile(r"select\s+\*", re.IGNORECASE)


def is_forbidden_select_star(sql: str) -> bool:
    text = _normalize(sql)
    if not text:
        return False
    head = _COUNT_STAR.match(text)
    if head:
        return bool(_SELECT_STAR.search(text[head.end() :]))
    return bool(_SELECT_STAR.search(text))


def is_allowed_count_star(sql: str) -> bool:
    text = _normalize(sql)
    return _COUNT_STAR.match(text) is not None


def _normalize(sql: str) -> str:
    no_block = re.sub(r"/\*.*?\*/", " ", sql, flags=re.DOTALL)
    lines = []
    for line in no_block.splitlines():
        if "--" in line:
            line = line.split("--", 1)[0]
        lines.append(line)
    return " ".join(" ".join(lines).split()).lower()