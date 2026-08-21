# Component Folder Examples

## React / Vite — feature components

**Before (flat):**

```
features/charts/components/
├── SeveritySection.tsx
├── SeveritySection.test.tsx
├── SeverityBarChart.tsx
├── SeverityBarChart.test.tsx
├── SeverityAlertsTable.tsx
└── SeverityAlertsTable.test.tsx
```

**After:**

```
features/charts/components/
└── SeveritySection/
    ├── SeveritySection.tsx
    ├── SeveritySection.test.tsx
    ├── SeverityBarChart/
    │   ├── SeverityBarChart.tsx
    │   └── SeverityBarChart.test.tsx
    └── SeverityAlertsTable/
        ├── SeverityAlertsTable.tsx
        └── SeverityAlertsTable.test.tsx
```

Parent imports children:

```tsx
import { SeverityBarChart } from "@/features/charts/components/SeveritySection/SeverityBarChart/SeverityBarChart";
import { SeverityAlertsTable } from "@/features/charts/components/SeveritySection/SeverityAlertsTable/SeverityAlertsTable";
```

---

## Sub-child — private to one child

`AnomalousLogTooltip` is only used by `LogsTableRow`:

```
LogsTableRow/
├── LogsTableRow.tsx
├── LogsTableRow.test.tsx
└── AnomalousLogTooltip/
    ├── AnomalousLogTooltip.tsx
    └── AnomalousLogTooltip.test.tsx
```

`LogsTableRow.tsx` imports:

```tsx
import { AnomalousLogTooltip } from "./AnomalousLogTooltip/AnomalousLogTooltip";
```

The parent table imports only `LogsTableRow` — never `AnomalousLogTooltip` directly.

---

## Next.js — shared components with client boundary

```
src/components/
└── DashboardNav/
    ├── DashboardNav.tsx        # "use client" if interactive
    └── DashboardNav.test.tsx

src/features/logs/components/
└── LogFilterModal/
    ├── LogFilterModal.tsx      # "use client"
    ├── LogFilterModal.test.tsx
    └── AssetMultiSelect/
        ├── AssetMultiSelect.tsx
        └── AssetMultiSelect.test.tsx
```

Route files stay in `app/`:

```
app/dashboard/page.tsx          # imports DashboardNav from @/components/...
```

---

## React Native — screen with nested UI

```
src/features/profile/components/
└── ProfileScreen/
    ├── ProfileScreen.tsx
    ├── ProfileScreen.test.tsx
    ├── ProfileHeader/
    │   ├── ProfileHeader.tsx
    │   ├── ProfileHeader.test.tsx
    │   └── AvatarBadge/
    │       ├── AvatarBadge.tsx
    │       └── AvatarBadge.test.tsx
    └── ProfileStats/
        ├── ProfileStats.tsx
        ├── ProfileStats.test.tsx
        └── StatItem/
            ├── StatItem.tsx
            └── StatItem.test.tsx
```

Platform-specific variant inside the child folder:

```
ProfileHeader/
├── ProfileHeader.tsx
├── ProfileHeader.ios.tsx
├── ProfileHeader.android.tsx
└── ProfileHeader.test.tsx
```

---

## Anti-patterns

**Flat siblings when one owns the other:**

```
components/
├── LogFilterModal.tsx
└── AssetMultiSelect.tsx        # only used by LogFilterModal — should be nested
```

**Sub-child imported by parent (leaks encapsulation):**

```
SeveritySection/
├── SeveritySection.tsx         # imports AnomalousLogTooltip directly — wrong
└── SeverityAlertsTable/
    └── AnomalousLogTooltip/    # should live under the child that uses it
```

**Barrel re-export hiding structure:**

```
SeveritySection/
├── index.ts                    # export { SeveritySection } from './SeveritySection' — avoid unless project standard
└── SeveritySection.tsx
```

**Logic in component files:**

```
SeveritySection/
├── SeveritySection.tsx         # 200 lines with fetch + reducer — extract to hooks/
└── useSeverityAlerts.ts        # belongs in features/charts/hooks/, not here
```
