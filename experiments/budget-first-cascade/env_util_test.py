import os
from pathlib import Path

from env_util import load_experiment_dotenv


def test_load_experiment_dotenv_reads_file(monkeypatch, tmp_path: Path):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    (tmp_path / ".env").write_text("GEMINI_API_KEY=from-dotenv\n", encoding="utf-8")
    assert load_experiment_dotenv(root=tmp_path) is True
    assert os.environ.get("GEMINI_API_KEY") == "from-dotenv"


def test_load_experiment_dotenv_does_not_override_existing_env(monkeypatch, tmp_path: Path):
    monkeypatch.setenv("GEMINI_API_KEY", "from-shell")
    (tmp_path / ".env").write_text("GEMINI_API_KEY=from-dotenv\n", encoding="utf-8")
    load_experiment_dotenv(root=tmp_path)
    assert os.environ.get("GEMINI_API_KEY") == "from-shell"


def test_load_experiment_dotenv_missing_file_is_noop(monkeypatch, tmp_path: Path):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    assert load_experiment_dotenv(root=tmp_path) is False
    assert "GEMINI_API_KEY" not in os.environ