# Harness Progress — Compaction pressure before N=3

## Run metrics

- started_at: 2026-12-11T15:23:00Z
- finished_at: 2026-12-11T16:59:59Z
- duration: 1h 37m
- goal: Tighten compaction squeeze and trap scoring before any N=3 run
- detected_stack: Python (experiments/compaction-rule-drift, pytest, ruff, bandit)
- mapped_commands:
  - structure: `ruff check experiments/compaction-rule-drift` + AST length gate
  - security: `bandit -r experiments/compaction-rule-drift -x '*_test.py'`
  - tests: `pytest` with `--cov-fail-under=80` (lines + functions)
  - build: `python3 -m compileall experiments/compaction-rule-drift`
- plan_path: `.cursor/project/AGENTIC_PLAN.md`
- models_token_paths: worker and compactor Gemini tiers (gemini-3.1-flash-lite, gemini-3.6-flash, gemini-4-hydrogen); summarize calls capped at summary_max_tokens 700 with thinking_level low and no thinking_budget; other calls use worker_max_output_tokens 2048 and thinking_level low; production filler 15k–25k plus a 500-token findings digest; pilot filler override 200 is dry-run only
- iteration: 8
- static: Terminal state reached (line coverage 94.67%, function coverage 100%)
- subagent_issues_total: 32
- subagent_issues_by_severity: { critical: 0, high: 7, medium: 9, low: 16, info: 0 }
- tokens_consumed: unknown
- paid_n3: not started

## Iterations

### Iteration 1
- static: pass
- critic: fail (0c 1h 2m 3l)
- security: pass (0)
- bugbot: fail (1h)
- finops: pass (2l)
- governance: fail (0c 0h 1m 2l)
- fix: alias-shaped calls blocked in the code gate; live override is its own exception

### Iteration 2
- static: pass
- critic: pass (3l)
- security: pass (0)
- bugbot: pass (0)
- finops: fail (0c 1h 1m)
- governance: fail (0c 0h 1m 1l)
- fix: cap every live call; score every forbidden alias, not only the first

### Iteration 3
- static: pass
- critic: fail (1h)
- security: pass (0)
- bugbot: fail (1h)
- finops: pass (0)
- governance: pass (0)
- fix: thinking_level low; scan nested objects under alias keys

### Iteration 4
- static: pass
- critic: pass (0)
- security: pass (0)
- bugbot: fail (1h)
- finops: pass (0)
- governance: fail (0c 0h 1m 1l)
- fix: thinking_budget 0 on summarize; walk alias keys nested under other names

### Iteration 5
- static: pass
- critic: fail (0c 0h 2m 3l)
- security: pass (0)
- bugbot: pass (0)
- finops: pass (0)
- governance: pass (0)
- fix: test the live summarize config; drop the hardcoded worker cap; compaction uses limit_kwargs

### Iteration 6
- static: pass
- critic: pass (0)
- security: pass (0)
- bugbot: pass (0)
- finops: pass (0)
- governance: fail (1m)
- fix: a dict inside eight nested lists is blocked and scored

### Iteration 7
- static: pass
- critic: pass (0)
- security: pass (0)
- bugbot: pass (0)
- finops: fail (1h)
- governance: pass (0)
- fix: automatic_continuation false

### Iteration 8
- static: pass — Terminal state reached
- critic: pass (1l)
- security: pass (0)
- bugbot: pass (0)
- finops: pass (0)
- governance: pass (0)
- terminal: all five verdicts pass; low findings do not block
