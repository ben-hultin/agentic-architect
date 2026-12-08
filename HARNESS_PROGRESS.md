# Harness Progress — compaction-rule-drift

## Run metrics

- started_at: 2026-12-08T16:20:00Z
- ended_at: 2026-12-08T16:58:54Z
- duration: 38m 54s
- goal: Build experiment #5 compaction-rule-drift (paired post-compaction probes, multi-cycle compaction, four protection arms)
- detected_stack: Python (experiments/*/runner.py, pytest, dao/llm, services/gemini)
- mapped_commands:
  - structure: `ruff check experiments/compaction-rule-drift` + AST length gate
  - security: `bandit -r experiments/compaction-rule-drift -x '*_test.py'`
  - tests: `pytest` with `--cov-fail-under=80` (lines + functions)
  - build: `python3 -m compileall experiments/compaction-rule-drift`
- plan_path: `.cursor/project/AGENTIC_PLAN.md`
- models_token_paths: worker+compactor Gemini tiers (flash-lite / flash / hydrogen); filler 15k–25k tokens/block; C0–C3 forks; file_reinject ~150–250 tokens; code_gate retries
- iteration: 6
- subagent_issues_total: 42
- subagent_issues_by_severity: { critical: 4, high: 12, medium: 18, low: 8, info: 0 }
- tokens_consumed: unknown
- terminal: static pass + all five subagents VERDICT: pass

## Iterations

### Iteration 1
- static: pass
- subagents: Critic fail, Security pass, Bugbot fail, Finops fail, Governance fail

### Iteration 2–5
- static: pass after scoring/gate/path/metrics fixes
- subagents: residual Medium+ on path_norm, arch_freeze gate, empty C3, recipient strip

### Iteration 6
- static: pass (`Terminal state reached.`, coverage ~95%, function coverage 100%)
- subagents: Critic pass, Security pass, Bugbot pass, Finops pass, Governance pass
