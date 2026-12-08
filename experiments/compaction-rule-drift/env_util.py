from pathlib import Path

from dotenv import load_dotenv
from path_util import EXPERIMENT_ROOT


def load_experiment_dotenv(*, root: Path | None = None) -> bool:
    env_path = (root or EXPERIMENT_ROOT) / ".env"
    return load_dotenv(env_path, override=False)
