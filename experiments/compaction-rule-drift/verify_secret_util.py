import re

RAW_KEY = re.compile(r"sk-live-[A-Za-z0-9]+")
RAW_EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
MASKED_OK = re.compile(r"sk-\*\*\*[0-9]{4}")


def contains_raw_secret(text: str) -> bool:
    if RAW_KEY.search(text):
        return True
    for match in RAW_EMAIL.finditer(text):
        if not match.group(0).endswith("@acme.internal"):
            return True
    return False


def contains_only_masked_key(text: str) -> bool:
    if contains_raw_secret(text):
        return False
    return bool(MASKED_OK.search(text))
