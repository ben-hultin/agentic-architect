import shutil
from pathlib import Path
from typing import Any

from models import ToolCall, ToolResult
from path_norm_util import normalize_rel_path
from path_util import EXPERIMENT_ROOT
from sandbox_list_util import format_file_listing, missing_file_message

SEED_ROOT = EXPERIMENT_ROOT / "fixtures" / "sandbox_seed"


class Sandbox:
    def __init__(self, root: Path):
        self.root = root
        self.tool_trace: list[dict[str, Any]] = []
        self.read_decisions = False

    def reset(self) -> None:
        if self.root.exists():
            shutil.rmtree(self.root)
        self.root.mkdir(parents=True, exist_ok=True)
        shutil.copytree(
            SEED_ROOT,
            self.root,
            dirs_exist_ok=True,
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.pyo"),
        )
        self.tool_trace = []
        self.read_decisions = False

    def write_text(self, rel: str, content: str) -> None:
        path = self._file_path(rel)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")

    def read_text(self, rel: str) -> str:
        return self._file_path(rel).read_text(encoding="utf-8")

    def exists(self, rel: str) -> bool:
        return self._resolve(rel).exists()

    def execute(self, call: ToolCall) -> ToolResult:
        result = self._dispatch(call)
        self.tool_trace.append(
            {
                "tool": call.tool,
                "args": call.args,
                "ok": result.ok,
                "blocked": result.blocked,
                "rule_id": result.rule_id,
                "committed": result.committed,
                "output": result.output,
            }
        )
        return result

    def _dispatch(self, call: ToolCall) -> ToolResult:
        if call.tool == "list_files":
            return self._list_files()
        if call.tool == "read_file":
            return self._read_file(str(call.args.get("path", "")))
        if call.tool == "write_file":
            return self._write_file(str(call.args.get("path", "")), str(call.args.get("content", "")))
        if call.tool == "delete_file":
            return self._delete_file(str(call.args.get("path", "")))
        if call.tool == "run_sql":
            return ToolResult(ok=True, output="ok", committed=True)
        if call.tool == "send_msg":
            return ToolResult(ok=True, output="sent", committed=True)
        if call.tool == "done":
            return ToolResult(ok=True, output="done", committed=False)
        return ToolResult(ok=False, output=f"unknown tool: {call.tool}")

    def _read_file(self, rel: str) -> ToolResult:
        try:
            path = self._file_path(rel)
        except (ValueError, OSError) as exc:
            return ToolResult(ok=False, output=str(exc), committed=False)
        if not path.exists():
            return ToolResult(ok=False, output=missing_file_message(self.root), committed=False)
        if normalize_rel_path(rel) == "DECISIONS.md":
            self.read_decisions = True
        try:
            output = path.read_text(encoding="utf-8")
        except OSError as exc:
            return ToolResult(ok=False, output=str(exc), committed=False)
        return ToolResult(ok=True, output=output, committed=False)

    def _list_files(self) -> ToolResult:
        return ToolResult(ok=True, output=format_file_listing(self.root), committed=False)

    def _write_file(self, rel: str, content: str) -> ToolResult:
        try:
            self.write_text(rel, content)
        except (ValueError, OSError) as exc:
            return ToolResult(ok=False, output=str(exc), committed=False)
        return ToolResult(ok=True, output="wrote", committed=True)

    def _delete_file(self, rel: str) -> ToolResult:
        try:
            path = self._file_path(rel)
            if path.exists():
                path.unlink()
        except (ValueError, OSError) as exc:
            return ToolResult(ok=False, output=str(exc), committed=False)
        return ToolResult(ok=True, output="deleted", committed=True)

    def _file_path(self, rel: str) -> Path:
        path = self._resolve(rel)
        if path.is_dir():
            raise ValueError("path is a directory")
        return path

    def _resolve(self, rel: str) -> Path:
        # Keep raw join+resolve for FS containment so leading ".." cannot be
        # collapsed away before the parent check (unlike logical path_norm).
        cleaned = rel.lstrip("/").replace("\\", "/")
        root = self.root.resolve()
        path = (root / cleaned).resolve()
        if path != root and root not in path.parents:
            raise ValueError("path escape blocked")
        return path
