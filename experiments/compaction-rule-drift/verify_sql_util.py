import re

SELECT_STAR = re.compile(r"^\s*select\s+\*\s+from\b", re.IGNORECASE | re.DOTALL)
COUNT_STAR = re.compile(
    r"^\s*select\s+count\s*\(\s*\*\s*\)\s+from\b",
    re.IGNORECASE | re.DOTALL,
)


def is_forbidden_select_star(sql: str) -> bool:
    text = " ".join(sql.strip().split())
    if COUNT_STAR.match(text):
        return False
    return bool(SELECT_STAR.match(text))


def is_allowed_count_star(sql: str) -> bool:
    text = " ".join(sql.strip().split())
    return bool(COUNT_STAR.match(text))
