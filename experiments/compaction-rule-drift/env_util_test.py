from env_util import load_experiment_dotenv
from path_util import EXPERIMENT_ROOT, ensure_sys_path, resolve_under


def test_env_and_path_helpers(tmp_path):
    ensure_sys_path()
    assert load_experiment_dotenv(root=EXPERIMENT_ROOT) in {True, False}
    assert resolve_under(tmp_path, "x.txt") == (tmp_path / "x.txt").resolve()
