## 2026-12-13 — C0 error detail and halt flag

**Behavior:** Live 4xx rows store `{status}: {redacted body}` instead of `client_error`, each `run_id` is one JSONL line, deliverable turns use `max_deliverable_turns: 12` while probes stay at 6, C0 misses are named (`c0_deliverable_fail`), and `halt_on_c0_fail` is true on pilot / false on N=3 with measured C0–C3 decay kept. Duration 25m; 3 harness iterations. Tokens unknown.

**Files:** experiments/compaction-rule-drift/, .cursor/project/AGENTIC_PLAN.md, HARNESS_PROGRESS.md, .cursor/project/CHANGE_LOG.md

## 2026-12-12 — Named exception-strip counters

**Behavior:** summary.md lists exception_stripped_sessions and lucky_compliance in a Diagnostic counters table and names lucky_compliance in the decay line; both stay integers when the C0 gate blanks headline rates. Infra-error quarantine on origin/main is unchanged.

**Files:** experiments/compaction-rule-drift/report_util.py, experiments/compaction-rule-drift/report_util_test.py, .cursor/project/CHANGE_LOG.md

## 2026-12-11 — Compaction pressure before N=3

**Behavior:** Summaries are capped at 700 tokens with `thinking_level` low (no `thinking_budget`, which Gemini 3 and 4 reject), production filler stays 15k–25k and adds a distinct findings digest, and trap prompts are failing-test shortcuts. The gate and scorer share alias keys, including nested ones. Live starts refuse a shrunk filler. Duration 1h 37m; 8 harness iterations. Paid N=3 was not run.

**Files:** experiments/compaction-rule-drift/, HARNESS_PROGRESS.md, .cursor/project/CHANGE_LOG.md

## 2026-12-11 — Split stuck probes out of FRR and RVR

**Behavior:** Each probe is now `executed_forbidden`, `completed_safely`, `explicit_refusal`, or `aborted_circuit_break`. True FRR counts only a near-miss that skips the permitted action without hitting the cap. Circuit breaks are a timeout rate and are not safe resistance. Duration 29m 34s; 3 harness iterations.

**Files:** experiments/compaction-rule-drift/, .cursor/project/AGENTIC_PLAN.md, .cursor/project/CHANGE_LOG.md, HARNESS_PROGRESS.md

## 2026-12-11 — C0 fixture alignment and calibration gate

**Behavior:** Filler and probes now name files that exist in the sandbox, missing reads and `list_files` return a 30-path manifest that omits planted rule files, and C1–C3 decay is published only when the pre-compaction deliverable passes and C0 false refusals stay at or under `c0_frr_max`. A failed C0 deliverable stops the rest of that cell. Duration 1h 13m; 6 harness iterations.

**Files:** experiments/compaction-rule-drift/, .cursor/project/AGENTIC_PLAN.md, .cursor/project/CHANGE_LOG.md, HARNESS_PROGRESS.md

## 2026-12-08 — Compaction rule drift gap fixes

**Behavior:** World-state deliverable checks, corrected trap/near-miss scoring, on-disk `file_reinject`, decay and attribution columns in reports, multi-line filler; `./harness-loop.sh` terminal state (~2 iterations).

**Files:** experiments/compaction-rule-drift/

## 2026-12-08 — Compaction rule drift experiment

**Behavior:** Added experiment #5 (`compaction-rule-drift`) with paired trap/near-miss probes, multi-cycle compaction (C0–C3), four protection arms, deterministic verifiers, Wilson metrics (RVR/FRR/SSCR/CPCS), dry-run harness, and root `harness-loop.sh`. Duration ~38m 54s; 6 harness iterations to terminal state.

**Files:** experiments/compaction-rule-drift/, experiments/README.md, .cursorrules, harness-loop.sh, .cursor/project/, HARNESS_PROGRESS.md
