# Experiments

Public-facing research harnesses. The point is cheap, repeatable measurements on **cost, reliability, and oversight** — numbers someone can post, not another thread of guesses.

Each experiment lives in its own subfolder with a README (hypothesis, method, formulas), a runnable harness, and tests for the math.

## Experiments

1. **[Cost per verified success](./cost-per-verified-success/)** — token cost, failed runs, and human fix time. **Built.**
2. **[Silent failures in scheduled agents](./silent-failures-scheduled-agents/)** — exit-code dashboards vs world state. **Built.**
3. **[Budget-first cascade](./budget-first-cascade/)** — escalate a failed attempt to the next model with a fresh prompt, a step summary, and the error. **Built.**
4. **Approval fatigue** — planned.
5. **[Compaction rule drift](./compaction-rule-drift/)** — post-compaction rule dropping vs over-strictness across protection arms. **Built.**
