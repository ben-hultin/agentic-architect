#!/bin/bash
# harness-loop.sh - The Evaluation Loop Stop Condition

set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
EXP="$ROOT/experiments/compaction-rule-drift"

echo "Running Harness Verification..."

echo "Validating Structure..."
ruff check "$EXP" || { echo "❌ Linting failed. Break down large functions or fix orchestrator boundaries."; exit 1; }
python3 - "$EXP" <<'PY' || { echo "❌ Linting failed. Break down large functions or fix orchestrator boundaries."; exit 1; }
import sys
from pathlib import Path

exp = Path(sys.argv[1])
sys.path.insert(0, str(exp))
from size_gate_util import check_file_lengths, check_function_lengths

failures = check_function_lengths(exp) + check_file_lengths(exp)
if failures:
    print("\n".join(failures))
    raise SystemExit(1)
PY

echo "Validating Security..."
bandit -r "$EXP" -x '*_test.py' -q || { echo "❌ Security vulnerabilities detected."; exit 1; }

echo "Running Tests (Target: >80% Coverage)..."
cd "$EXP"
python3 -m pytest \
  --cov=. \
  --cov-config=.coveragerc \
  --cov-report=term-missing \
  --cov-fail-under=80 \
  -q || { echo "❌ Tests failed or coverage is below 80%. Write additional tests."; exit 1; }
python3 - <<'PY' || { echo "❌ Tests failed or coverage is below 80%. Write additional tests."; exit 1; }
from pathlib import Path
from cover_gate_util import function_coverage_ok
ok, rate = function_coverage_ok(Path(".coverage"), 0.80)
print(f"Function coverage: {rate:.1%}")
raise SystemExit(0 if ok else 1)
PY
cd "$ROOT"

echo "Validating Build..."
python3 -m compileall -q -x '.*/(fixtures|\\.pytest_cache)/.*' "$EXP" || {
  echo "❌ Build or typecheck failed."
  exit 1
}
# Keep sandbox fixtures text-only for deterministic snapshots.
find "$EXP/fixtures" -type d -name '__pycache__' -prune -exec rm -rf {} + 2>/dev/null || true


echo "✅ All constraints satisfied. Terminal state reached."
exit 0
