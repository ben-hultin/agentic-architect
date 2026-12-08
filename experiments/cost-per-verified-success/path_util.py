import sys
from pathlib import Path

EXPERIMENT_ROOT = Path(__file__).resolve().parent


def ensure_sys_path() -> Path:
    root = str(EXPERIMENT_ROOT)
    if root not in sys.path:
        sys.path.insert(0, root)
    from env_util import load_experiment_dotenv

    load_experiment_dotenv()
    return EXPERIMENT_ROOT
