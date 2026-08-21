# Harness Subagent Prompts

Full prompt shapes for the four subagent reviews in the harness loop. The lead agent launches these via the Task tool **after** `./harness-loop.sh` passes. Launch all four in parallel in a single message.

**Blocking rule:** Medium severity and above blocks terminal state. Low/info findings are logged to `HARNESS_PROGRESS.md` but do not block.

---

## 1. Harness Critic (SOLID + architecture)

**Task tool settings:**

- `subagent_type`: `generalPurpose`
- `description`: `Harness Critic`
- `run_in_background`: `false`

**Prompt:**

```text
Full Repository Path: <absolute repository path>
Diff: branch changes
Custom Instructions: You are a harsh architecture critic. Do not be forgiving or soft-pedal issues. Praise is not useful. Read skills/react-component-folders/SKILL.md and .cursorrules at the project root. Review every changed file for SOLID violations (SRP, OCP, LSP, ISP, DIP), separation of concerns, feature boundaries, function length (>50 lines), presentational vs data-fetching split, and react-component-folders compliance (folder layout, import paths, sub-child privacy, export const vs default export). Report findings sorted by severity (highest first). Return VERDICT: pass only if zero Medium or higher findings. Return VERDICT: fail if any Medium, High, or Critical finding exists. Format each finding as: Severity | Location (file:line) | Finding | Fix.
```

**Parse result:**

- Look for `VERDICT: pass` or `VERDICT: fail`
- If fail or any Medium+ finding in the table, the gate fails
- Log Low/info findings to `HARNESS_PROGRESS.md` without blocking

---

## 2. Security Review

**Task tool settings:**

- `subagent_type`: `security-review`
- `description`: `Security Review`
- `run_in_background`: `false`

Follow [`skills-cursor/review-security/SKILL.md`](../../skills-cursor/review-security/SKILL.md) exactly.

**Prompt:**

```text
Full Repository Path: <absolute repository path>
Diff: branch changes
Custom Instructions: Focus on code changed for [GOAL]. Flag injection, auth gaps, exposed secrets, insecure API routes, and unsafe client-side data handling.
```

Default to `Diff: branch changes`. Use `uncommitted changes` only when the user asked to review dirty working tree only.

**Parse result:**

- Summarize per review-security skill
- Medium+ findings block the gate
- Low/info logged only

---

## 3. Bugbot

**Task tool settings:**

- `subagent_type`: `bugbot`
- `description`: `Bugbot`
- `run_in_background`: `false`

Follow [`skills-cursor/review-bugbot/SKILL.md`](../../skills-cursor/review-bugbot/SKILL.md) exactly.

**Prompt:**

```text
Full Repository Path: <absolute repository path>
Diff: branch changes
Custom Instructions: Focus on edge cases and logic bugs in code changed for [GOAL]. Check null/undefined paths, race conditions, error handling, off-by-one, stale state, and missing loading/error UI states.
```

Default to `Diff: branch changes`. If diff computation fails, retry once with `Diff: natural language` and a `Change Description` per review-bugbot skill.

**Parse result:**

- Summarize per review-bugbot skill (Severity, Location, Finding table)
- Medium+ findings block the gate
- Low/info logged only

---

## 4. Live Test (browser)

**Task tool settings:**

- `subagent_type`: `generalPurpose`
- `description`: `Live Test`
- `run_in_background`: `false`

**Prompt:**

```text
Full Repository Path: <absolute repository path>
Goal: [GOAL]
Routes to test: [ROUTES — e.g. /settings, /dashboard]

Start the dev server (npm run dev or project equivalent) in background if not already running. Use cursor-ide-browser MCP. Workflow: browser_navigate → browser_lock({ action: "lock" }) → interact → browser_lock({ action: "unlock" }).

For each route: navigate, take browser_snapshot and browser_take_screenshot, interact with key UI (clicks, toggles, form submit, navigation), check for runtime errors, broken layout, overflow, missing content, hydration errors, and console errors. Test desktop viewport; test mobile viewport if the goal touches responsive UI.

Return VERDICT: pass only if zero Medium or higher issues. Return VERDICT: fail if any Medium, High, or Critical issue exists. Format each finding: Severity | Location (route/element) | Finding | Evidence (screenshot description or error text).
```

**Parse result:**

- Look for `VERDICT: pass` or `VERDICT: fail`
- Medium+ runtime errors, layout breaks, or broken interactions block the gate

---

## Retry guidance

| Subagent | Retry when |
| -------- | ---------- |
| Harness Critic | Wrong prompt shape or missing `Full Repository Path` — fix and retry once |
| Security Review | Wrong prompt shape — fix and retry once per review-security skill |
| Bugbot | Wrong prompt shape — fix and retry once; if diff fails, retry with `natural language` diff |
| Live Test | Dev server failed to start — fix port/config and retry once; browser MCP auth failure — report blocker to user |

Do not retry more than once for the same failure. If a subagent cannot complete, log the blocker in `HARNESS_PROGRESS.md` and ask the user whether to skip that gate or fix the environment.

---

## Parallel launch example

In one message, launch four Task calls:

1. Harness Critic — `generalPurpose`, prompt above
2. Security Review — `security-review`, prompt above
3. Bugbot — `bugbot`, prompt above
4. Live Test — `generalPurpose`, prompt above with routes filled in

Wait for all four to finish before deciding whether to loop back to implement.

---

## Terminal state

Both gates must pass:

1. `./harness-loop.sh` exit 0 and prints `Terminal state reached.`
2. All four subagents return `VERDICT: pass` (zero Medium+ findings)
