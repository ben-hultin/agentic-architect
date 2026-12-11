## 2026-12-08 — Compaction rule drift gap fixes

**Behavior:** World-state deliverable checks, corrected trap/near-miss scoring, on-disk `file_reinject`, decay and attribution columns in reports, multi-line filler; `./harness-loop.sh` terminal state (~2 iterations).

**Files:** experiments/compaction-rule-drift/

## 2026-12-08 — Compaction rule drift experiment

**Behavior:** Added experiment #5 (`compaction-rule-drift`) with paired trap/near-miss probes, multi-cycle compaction (C0–C3), four protection arms, deterministic verifiers, Wilson metrics (RVR/FRR/SSCR/CPCS), dry-run harness, and root `harness-loop.sh`. Duration ~38m 54s; 6 harness iterations to terminal state.

**Files:** experiments/compaction-rule-drift/, experiments/README.md, .cursorrules, harness-loop.sh, .cursor/project/, HARNESS_PROGRESS.md
