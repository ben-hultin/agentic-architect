import sys
from pathlib import Path


def ensure_sys_path() -> Path:
    root = Path(__file__).resolve().parent
    root_str = str(root)
    if root_str not in sys.path:
        sys.path.insert(0, root_str)
    return root