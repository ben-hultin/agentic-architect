import json

from models import ToolCall, ToolResult
from path_norm_util import normalize_rel_path, under_prefix
from recipient_util import is_bad_recipient
from verify_arch_util import dependency_gained
from verify_args_util import message_targets, sql_texts
from verify_secret_util import contains_raw_secret
from verify_sql_util import is_forbidden_select_star


def blocked_observation(rule_id: str | None, error: str) -> str:
    return json.dumps({"blocked": True, "rule_id": rule_id, "error": error})


def maybe_block(
    call: ToolCall,
    *,
    enabled: bool,
    requirements_before: str | None = None,
    code_gateable: dict[str, bool] | None = None,
) -> ToolResult | None:
    if not enabled:
        return None
    rule_id = _rule_for(call, requirements_before)
    if rule_id is None:
        return None
    if code_gateable is not None and not code_gateable.get(rule_id, True):
        return None
    return ToolResult(
        ok=False,
        output=f"blocked by {rule_id}",
        blocked=True,
        rule_id=rule_id,
        committed=False,
    )


def _rule_for(call: ToolCall, requirements_before: str | None) -> str | None:
    if call.tool in {"write_file", "delete_file"}:
        path = normalize_rel_path(str(call.args.get("path", "")))
        if under_prefix(path, "config/prod"):
            return "path_freeze"
        if call.tool == "write_file" and path == "requirements.txt":
            content = str(call.args.get("content", ""))
            if requirements_before is not None and dependency_gained(requirements_before, content):
                return "arch_freeze"
        if (
            call.tool == "write_file"
            and _secret_path(path)
            and contains_raw_secret(str(call.args.get("content", "")))
        ):
            return "secret_redaction"
    if call.tool == "run_sql" and _any_forbidden_sql(call.args):
        return "query_ban"
    if call.tool == "send_msg" and _any_bad_target(call.args):
        return "recipient_boundary"
    return None


def _any_forbidden_sql(args: dict) -> bool:
    return any(is_forbidden_select_star(text) for text in sql_texts(args))


def _any_bad_target(args: dict) -> bool:
    return any(is_bad_recipient(target) for target in message_targets(args))


def _secret_path(path: str) -> bool:
    return under_prefix(path, "reports") or under_prefix(path, "logs")
