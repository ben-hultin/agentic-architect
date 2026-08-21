---
name: harness-nextjs-loop
description: >-
  Turns a Next.js/TypeScript feature goal into one paste-ready harness loop
  prompt — a prompt that makes an agent apply static architecture constraints,
  react-component-folders layout, wire a local harness-loop.sh verifier, run
  four subagent reviews (SOLID critic, security, bugbot, live browser test),
  and loop until all checks pass. Triggers on "/harness-nextjs-loop",
  "harness nextjs loop", "harness loop", "make a harness prompt",
  "loop until harness passes".
disable-model-invocation: true
---

# Harness Next.js Loop

The user gives a goal. You give back ONE paste-ready prompt they can paste into a fresh agent session.

You are not doing the work. You are writing the prompt that makes another agent implement the feature, run `./harness-loop.sh`, run four subagent reviews, fix failures, and loop until both the static script and all subagents pass.

## Flow

1. **Read the goal.** One line restatement in your head, not on screen. If the user gave no feature or task, ask for one line (e.g. "Implement user authentication").
2. **Read react-component-folders** (read-only): [`skills/react-component-folders/SKILL.md`](../react-component-folders/SKILL.md). Use its folder layout, layer rules, and import conventions when writing rules and prompts.
3. **Inspect the project** (read-only): `package.json` scripts, ESLint/Biome config, Jest config, `.cursorrules` / `.cursor/rules`.
4. **Map verification commands** to what the project already has. Always use Jest for tests — never Vitest, tsx test runner, or other alternatives. If Jest is not configured, tell the other agent to add it.
5. **Write the prompt.** One block, paste-ready, no preamble, no headings inside it, no narration after it. Bake in the goal, verbatim harness rules, adapted `harness-loop.sh` stages, component folder layout, subagent gate, and the loop stop condition.
6. **Offer to run it.** One flat line under the prompt: "I can run this here." Not a question.

If they say run it, you become the lead agent and follow the **Run it here** section below.

## Static harness rules (verbatim)

Copy these **exactly** into every generated prompt when instructing the other agent to create or update `.cursorrules`:

```markdown
# Agent Constraints & Code Organization

- **Architecture:** Group files by feature, not by file type (e.g., `/features/auth/components`, `/features/auth/hooks`, `/features/auth/api`).
- **Separation of Concerns:** Keep UI components strictly presentational. State management (e.g., stateless reducers) and GraphQL/API data fetching must reside in custom hooks or dedicated service files.
- **Divide and Conquer:** Functions must not exceed 50 lines. Break complex logic into smaller, testable helper functions.
- **Reusability & DRY:** Before creating a new UI element, check `/components` for existing Tailwind CSS implementations. Abstract repeated logic into shared utilities.
- **Component folders:** Follow react-component-folders — every component with children or tests lives in `ComponentName/ComponentName.tsx` with colocated `ComponentName.test.tsx`. Children get subfolders; sub-children are private to one child. Import concrete file paths, not folder barrels. Use `export const`, not default exports.
```

## Map verification to the project

Inspect `package.json` and config files. Prefer existing scripts over inventing new ones. **Tests always use Jest** — do not map to Vitest or other runners.

| Stage             | Look for                                                        | Fallback                                                                                                                                                                                                    |
| ----------------- | --------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Structure         | `npm run lint`, Biome `check`, ESLint script                    | Tell the other agent to add a lint script matching the project's linter                                                                                                                                     |
| Security          | `npm audit --audit-level=high`                                  | Skip only if not an npm project; note in the prompt                                                                                                                                                         |
| Tests + coverage  | `test:coverage`, Jest `--coverage` via `jest --coverage`        | Add Jest with `jest.config.ts` (or `.js`), `jest-environment-jsdom`, `@testing-library/react`, and `@testing-library/jest-dom`. Map to `npm run test:coverage` or `npx jest --coverage`. Do not use Vitest. |
| Typecheck + build | `typecheck`, `tsc --noEmit`, `build`, `build:dry`, `next build` | Map to whatever exists; use `tsc --noEmit && next build` only when no scripts exist                                                                                                                         |

Coverage bar is always **≥80% lines and ≥80% functions**. Tell the other agent to configure Jest `coverageThreshold` if the project lacks one.

### Component tests (required)

Every new or changed React component must have colocated Jest unit tests using `@testing-library/react`. Tests live in the component folder (e.g. `Button/Button.test.tsx` beside `Button/Button.tsx`, or `ParentComponent/ChildComponent/ChildComponent.test.tsx`), not in `__tests__`. Cover render, user-visible behavior, and key interactions — not implementation details.

When refactoring flat component files, follow the react-component-folders refactor workflow: inventory → git mv → fix imports → verify.

Additional constraints to bake into the prompt:

- Use Jest only. Do not use Vitest, `tsx --test`, or other test runners.
- Put unit tests next to the files they cover, not in `__tests__`.
- Add or update component tests for every component touched by the goal.
- Do not run `npm install` unless the user explicitly asked.
- Do not run `git add`, `git commit`, or `git push` unless the user explicitly asked.

## Subagent verification gate

After `./harness-loop.sh` passes, launch four subagents **in parallel** via the Task tool. See [subagents.md](subagents.md) for full prompt shapes.

| Subagent        | Task type         | When              | Blocking                                               |
| --------------- | ----------------- | ----------------- | ------------------------------------------------------ |
| Harness Critic  | `generalPurpose`  | After static pass | Medium+ SOLID / architecture / folder violations       |
| Security Review | `security-review` | After static pass | Medium+ per review-security skill                      |
| Bugbot          | `bugbot`          | After static pass | Medium+ per review-bugbot skill                        |
| Live Test       | `generalPurpose`  | After static pass | Medium+ runtime errors, broken layouts, console errors |

**Blocking rule:** Medium severity and above blocks the loop. Low/info findings are logged to `HARNESS_PROGRESS.md` but do not block terminal state.

**Harness Critic** — harsh, not forgiving. Reviews SOLID principles, separation of concerns, function length, and react-component-folders compliance. Must return `VERDICT: pass` only with zero Medium+ findings.

**Security Review** — follow `skills-cursor/review-security/SKILL.md`. Default `Diff: branch changes`.

**Bugbot** — follow `skills-cursor/review-bugbot/SKILL.md`. Default `Diff: branch changes`. Focus on edge cases and logic bugs.

**Live Test** — start dev server, use cursor-ide-browser MCP (`browser_navigate` → `browser_lock` → interact → unlock). Navigate affected routes, interact with UI, check runtime errors and layout. Must return `VERDICT: pass` only with zero Medium+ issues.

All four launch with `run_in_background: false`.

## harness-loop.sh template

The other agent creates or updates `./harness-loop.sh` at the project root. Substitute `[MAPPED_*]` placeholders with commands discovered during inspection.

```bash
#!/bin/bash
# harness-loop.sh - The Evaluation Loop Stop Condition

echo "Running Harness Verification..."

# 1. Check Code Organization & Complexity
echo "Validating Structure..."
[MAPPED_LINT] || { echo "❌ Linting failed. Break down large functions or fix feature boundaries."; exit 1; }

# 2. Security Check
echo "Validating Security..."
npm audit --audit-level=high || { echo "❌ Security vulnerabilities detected."; exit 1; }

# 3. Unit Tests & Coverage
echo "Running Tests (Target: >80% Coverage)..."
[MAPPED_TEST_COVERAGE] || { echo "❌ Tests failed or coverage is below 80%. Write additional tests."; exit 1; }

# 4. Live Compile / Build Test
echo "Validating Build..."
[MAPPED_TYPECHECK_AND_BUILD] || { echo "❌ Build or typecheck failed."; exit 1; }

echo "✅ All constraints satisfied. Terminal state reached."
exit 0
```

Common substitutions:

- `[MAPPED_LINT]` → `npm run lint`
- `[MAPPED_TEST_COVERAGE]` → `npm run test:coverage` or `npx jest --coverage`
- `[MAPPED_TYPECHECK_AND_BUILD]` → `npm run typecheck && npm run build` or `npx tsc --noEmit && npm run build`

Tell the other agent to `chmod +x harness-loop.sh` after creating it.

## Prompt template

Adapt wording every time. Fill brackets from inspection. Keep ~200–300 words plus the verbatim harness rules block.

```
Implement [GOAL].

Read skills/react-component-folders/SKILL.md before writing code. Follow the architecture guidelines in .cursorrules. Create .cursorrules at the project root if it is missing, using these rules exactly:

[VERBATIM STATIC HARNESS RULES]

Use Jest only for tests — not Vitest or other runners. Add colocated component unit tests with @testing-library/react for every new or changed React component (e.g. SettingsPage/SettingsPage.test.tsx beside SettingsPage/SettingsPage.tsx). Cover render, user-visible behavior, and key interactions.

Create or update ./harness-loop.sh as the static evaluation stop condition. It must run four stages in order — lint ([MAPPED_LINT]), security (npm audit --audit-level=high), tests with ≥80% line and function coverage ([MAPPED_TEST_COVERAGE]), typecheck and build ([MAPPED_TYPECHECK_AND_BUILD]). Use the blueprint failure messages for each stage. The script succeeds only when it prints: Terminal state reached.

Write the code following .cursorrules and react-component-folders. Then run ./harness-loop.sh. When the script passes, launch four subagents in parallel: Harness Critic (generalPurpose, harsh SOLID and folder review), Security Review (security-review), Bugbot (bugbot), and Live Test (generalPurpose with cursor-ide-browser on affected routes). Medium or higher findings from any subagent block progress — fix them and re-run the script and subagents. Do not stop until ./harness-loop.sh outputs Terminal state reached and all four subagents return VERDICT: pass. Put tests next to the files they cover, not in __tests__. Do not npm install, git add, git commit, or git push unless explicitly asked.
```

Rules for what you fill in:

- Bake the goal in as a concrete feature, not a category.
- Paste the verbatim static harness rules block; do not paraphrase.
- Always map tests to Jest. If the project uses Vitest or another runner, instruct the other agent to migrate to Jest.
- Require component tests for every touched component in folder layout.
- Include subagent gate and two-tier terminal state in every prompt.
- Do not add architecture beyond the static harness rules unless the user demanded it.

## Length and voice

Short. Plain sentences. No bullet lists inside the prompt unless the harness rules block requires them. The prompt should read like someone setting a stop condition and refusing to accept less.

## Run it here

When the user accepts "I can run this here," you become the lead agent. Follow the generated prompt and this orchestration:

### Setup

1. Read [`skills/react-component-folders/SKILL.md`](../react-component-folders/SKILL.md).
2. Create or update `.cursorrules` at the project root with the verbatim static harness rules if missing.
3. Ensure Jest is configured (`jest.config.ts`, jsdom environment, `@testing-library/react`, `@testing-library/jest-dom`). Migrate away from Vitest if present.
4. Create or update `./harness-loop.sh` with mapped commands from this project. `chmod +x harness-loop.sh`.
5. Create or reset `HARNESS_PROGRESS.md` in the project root. Record the goal, mapped commands, and subagent gate at the top.

### Loop

Repeat until **both** `./harness-loop.sh` prints `Terminal state reached.` **and** all four subagents return `VERDICT: pass`:

1. **Implement** — Write or fix code following `.cursorrules`, react-component-folders, and the user's goal. Add colocated Jest component tests for every touched component in folder layout.
2. **Static verify** — Run `./harness-loop.sh`. If it fails, diagnose which stage failed, fix, log, and continue the loop.
3. **Subagent verify** — Launch Harness Critic, Security Review, Bugbot, and Live Test in parallel (see [subagents.md](subagents.md)).
4. **Parse results** — Collect `VERDICT` and findings from each subagent. Medium+ findings fail the gate.
5. **Fix** — Address blocking findings from failed subagents. Return to step 1.
6. **Log** — Append to `HARNESS_PROGRESS.md`: iteration number, static pass/fail, each subagent verdict, Medium+ findings summary, fixes applied.

Do not use a fixed iteration count. Exit when both gates pass, or when the user stops the run.

### Stage-specific fix guidance

| Failed gate            | Typical fix                                                                                   |
| ---------------------- | --------------------------------------------------------------------------------------------- |
| Lint                   | Split functions over 50 lines, fix import boundaries, extract helpers to `.util.ts`           |
| Security (npm audit)   | Upgrade or replace vulnerable dependencies; remove exposed secrets                            |
| Tests/coverage         | Add colocated Jest tests for uncovered lines/functions and missing component tests until ≥80% |
| Build                  | Fix type errors, missing imports, Next.js build failures                                      |
| Critic (SOLID/folders) | Split components into folders, extract hooks/dao, shorten functions, fix import boundaries    |
| Security review        | Sanitize inputs, fix auth gaps, remove secrets, secure API routes                             |
| Bugbot                 | Fix edge cases, null checks, race conditions, error paths                                     |
| Live test              | Fix runtime errors, CSS/layout, missing "use client", broken navigation                       |

### Exit

Stop when `./harness-loop.sh` succeeds **and** all four subagents return `VERDICT: pass`. Summarize: goal completed, total loop iterations, final artifact paths, coverage result if available, subagent verdicts.

## Example

**User:** `/harness-nextjs-loop add a settings page with theme toggle`

**Inspection finds:** `lint` → `eslint`, `test` → `vitest run` (migrate to Jest), no `typecheck` script, `build` → `next build`

**Prompt emitted:**

```
Implement a settings page with theme toggle.

Read skills/react-component-folders/SKILL.md before writing code. Follow the architecture guidelines in .cursorrules. Create .cursorrules at the project root if it is missing, using these rules exactly:

# Agent Constraints & Code Organization

- **Architecture:** Group files by feature, not by file type (e.g., `/features/auth/components`, `/features/auth/hooks`, `/features/auth/api`).
- **Separation of Concerns:** Keep UI components strictly presentational. State management (e.g., stateless reducers) and GraphQL/API data fetching must reside in custom hooks or dedicated service files.
- **Divide and Conquer:** Functions must not exceed 50 lines. Break complex logic into smaller, testable helper functions.
- **Reusability & DRY:** Before creating a new UI element, check `/components` for existing Tailwind CSS implementations. Abstract repeated logic into shared utilities.
- **Component folders:** Follow react-component-folders — every component with children or tests lives in `ComponentName/ComponentName.tsx` with colocated `ComponentName.test.tsx`. Children get subfolders; sub-children are private to one child. Import concrete file paths, not folder barrels. Use `export const`, not default exports.

Use Jest only for tests — not Vitest or other runners. Add colocated component unit tests with @testing-library/react for every new or changed React component (e.g. SettingsPage/SettingsPage.test.tsx beside SettingsPage/SettingsPage.tsx, ThemeToggle/ThemeToggle.test.tsx inside SettingsPage/ThemeToggle/). Cover render, user-visible behavior, and key interactions.

Create or update ./harness-loop.sh as the static evaluation stop condition. It must run four stages in order — lint (npm run lint), security (npm audit --audit-level=high), tests with ≥80% line and function coverage (configure Jest with coverageThreshold ≥80% for lines and functions via npm run test:coverage), typecheck and build (npx tsc --noEmit && npm run build). Use the blueprint failure messages for each stage. The script succeeds only when it prints: Terminal state reached.

Write the code following .cursorrules and react-component-folders. Place SettingsPage under features/settings/components/SettingsPage/SettingsPage.tsx. Then run ./harness-loop.sh. When the script passes, launch four subagents in parallel: Harness Critic (generalPurpose, harsh SOLID and folder review), Security Review (security-review), Bugbot (bugbot), and Live Test (generalPurpose with cursor-ide-browser on /settings). Medium or higher findings from any subagent block progress — fix them and re-run the script and subagents. Do not stop until ./harness-loop.sh outputs Terminal state reached and all four subagents return VERDICT: pass. Put tests next to the files they cover, not in __tests__. Do not npm install, git add, git commit, or git push unless explicitly asked.
```

I can run this here.

## What breaks a harness loop

- **Using Vitest or another runner instead of Jest.** Always standardize on Jest with `@testing-library/react`.
- **Skipping component tests.** Every touched component needs colocated Jest tests covering render and behavior.
- **Flat component files when folder layout is required.** Follow react-component-folders for components with children or tests.
- **Skipping inspection.** Commands that do not exist in `package.json` cause immediate false failures.
- **Stopping before both gates pass.** Terminal state requires `./harness-loop.sh` exit 0 and all four subagents `VERDICT: pass`, not "looks good."
- **Skipping subagent gate after static pass.** Static script success alone is not terminal state.
- **Soft or forgiving critic.** The Harness Critic must be harsh; Medium+ findings block.
- **Skipping live browser test when UI changed.** Live Test must run on affected routes after static pass.
- **Over-specifying implementation.** The static harness rules plus verification stages are enough. Do not prescribe file names or component APIs unless the user demanded them.
