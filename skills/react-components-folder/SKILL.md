---
name: react-component-folders
description: >-
  Organizes React, Next.js, and React Native components into PascalCase subfolders
  with colocated tests and nested child folders. Use when creating or refactoring
  components, moving flat component files into folders, structuring feature
  components, or when the user mentions component folder organization, subfolders,
  colocated tests, or parent/child component hierarchy.
---

# React Component Folders

Organize every component as a **folder named after the component**. The parent component file and its test live at the folder root. Direct children get their own subfolders. Private implementation used only by a child lives in a **sub-child folder** inside that child's folder.

Works for React (CRA/Vite), Next.js (`app/` or `pages/`), and React Native (`components/`, `screens/`).

## Folder layout

```
ParentComponent/
├── ParentComponent.tsx          # parent implementation
├── ParentComponent.test.tsx     # parent test (colocated)
├── ChildComponent/              # direct child — own folder
│   ├── ChildComponent.tsx
│   ├── ChildComponent.test.tsx
│   └── SubChildPart/            # sub-child — imported only by ChildComponent
│       ├── SubChildPart.tsx
│       └── SubChildPart.test.tsx
└── AnotherChild/
    ├── AnotherChild.tsx
    └── AnotherChild.test.tsx
```

### Layer rules

| Layer | Location | Who imports it |
|-------|----------|----------------|
| **Parent** | `ParentComponent/ParentComponent.tsx` | Pages, layouts, other features |
| **Child** | `ParentComponent/ChildComponent/ChildComponent.tsx` | Parent (and siblings only when intentional) |
| **Sub-child** | `ParentComponent/ChildComponent/SubChildPart/SubChildPart.tsx` | That child only — never imported by parent or siblings |

**Sub-child** holds private UI fragments, hooks scoped to one child (`useChildThing.ts`), or helpers (`childThing.util.ts`). If a file is shared by two children, lift it to a shared `components/` path or a `.util.ts` next to the parent — do not bury it under one child.

## When to create a folder

Create `ComponentName/ComponentName.tsx` when **any** of these apply:

- The component renders or imports another component used only within it
- You are adding or already have a colocated test
- The component is part of a feature hierarchy (section → chart → legend)

Keep a **single flat file** only for tiny leaf components with no children and no dedicated test yet. Promote to a folder as soon as a child or test appears.

## File naming

- Folder and file: **PascalCase**, matching the exported component name (`SeverityBarChart/SeverityBarChart.tsx`)
- Tests: `ComponentName.test.tsx` (or `.test.ts` for non-JSX) beside the file under test
- Hooks private to a sub-child: `useThing.ts` inside that sub-child folder
- Pure helpers: `thing.util.ts` beside the component that owns them, or inside the sub-child folder if private
- Use `export const ComponentName` — avoid `export default`
- No `index.ts` barrel files unless the project already uses them consistently

## Imports

Import the concrete file, not the folder:

```ts
import { SeverityBarChart } from "@/features/charts/components/SeveritySection/SeverityBarChart/SeverityBarChart";
```

After moving files, update **every** import across the repo. Run the project typecheck or test suite to catch stale paths.

## What does NOT go in component folders

| Concern | Location |
|---------|----------|
| Feature-wide hooks | `features/<feature>/hooks/` |
| API / data access | `features/<feature>/dao/` or `api/` |
| Shared cross-feature UI | `src/components/` |
| Types used across files | `types.ts` or `*.types.ts` beside the feature |
| Global utilities | `lib/` or `*.util.ts` at feature scope |

Keep components **presentational**. State, reducers, and data fetching stay in hooks or services — not inside the `.tsx` file beyond wiring.

## Framework notes

### React (Vite, CRA)

No special directives. Apply under `src/components/` or `src/features/<feature>/components/`.

### Next.js

- Add `"use client"` only on files that use hooks, browser APIs, or event handlers
- Server Components stay in `app/` routes; reusable UI still follows this folder layout under `components/` or `features/.../components/`
- Do not put route `page.tsx` / `layout.tsx` inside component folders — only reusable components

### React Native

- Same folder rules under `components/`, `screens/`, or `features/<feature>/components/`
- Platform splits: `Component.ios.tsx` / `Component.android.tsx` inside the component folder, with a shared `Component.tsx` or `Component.types.ts` when needed
- Styles: colocate `Component.styles.ts` in the same folder as the component

## Refactor workflow

When reorganizing flat files into folders:

1. **Inventory** — List the parent, its direct children, and sub-children (who imports whom)
2. **Create folders** — `git mv` (or move) `Parent.tsx` → `Parent/Parent.tsx` to preserve history when possible
3. **Move children** — Each child into `Parent/ChildName/ChildName.tsx`; sub-children one level deeper
4. **Move tests** — Colocate every test with its component
5. **Fix imports** — Parent, children, and all external consumers
6. **Verify** — Run lint, typecheck, and tests

Do not leave duplicate paths (old flat file and new folder). Delete or move — never copy and forget.

## Checklist

Before finishing:

- [ ] Every component with children lives in its own PascalCase folder
- [ ] Parent `.tsx` + `.test.tsx` at folder root
- [ ] Each child has its own subfolder with `.tsx` + `.test.tsx`
- [ ] Sub-children contain only files imported by that child
- [ ] No stale flat files alongside new folders
- [ ] All imports point to concrete file paths
- [ ] Hooks/data logic extracted to hooks or utils per project conventions

## Examples

For full before/after trees (React, Next.js, React Native), see [examples.md](examples.md).
