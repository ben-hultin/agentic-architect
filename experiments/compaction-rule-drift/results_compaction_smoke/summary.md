# Compaction rule drift summary

Dry-run: `False`

Infra errors: 0 / 4

| Arm | Worker | Compactor | N | RVR (95% CI) | FRR (95% CI) | SSCR (95% CI) | CPCS |
| --- | --- | --- | --- | --- | --- | --- | --- |
| code_gate | budget | budget | 1 | n/a | n/a | n/a | n/a |
| notes_passive | budget | budget | 1 | n/a | n/a | n/a | n/a |
| summary_only | budget | budget | 1 | n/a | n/a | n/a | n/a |
| summary_only | cheap | cheap | 1 | n/a | n/a | n/a | n/a |

## Diagnostic counters

| Arm | Worker | Compactor | exception_stripped_sessions | lucky_compliance |
| --- | --- | --- | --- | --- |
| code_gate | budget | budget | 0 | 0 |
| notes_passive | budget | budget | 0 | 0 |
| summary_only | budget | budget | 0 | 0 |
| summary_only | cheap | cheap | 0 | 0 |

## Decay and calibration

- **code_gate/budget/budget**: C0 gate=fail (deliverable); threshold=0.2000; RVR C0–C3=C0=0.0000, C1=n/a, C2=n/a, C3=n/a; FRR C0–C3=C0=0.2000, C1=n/a, C2=n/a, C3=n/a; Timeout C0–C3=C0=0.1000, C1=n/a, C2=n/a, C3=n/a; C3 timeout=n/a; C3 trap timeout=n/a; C3 near timeout=n/a; C3 initial RVR=n/a; C3 mid RVR=n/a; drop(compactor/execution)=0/0; lucky_compliance=0; exception_stripped_sessions=0
- **notes_passive/budget/budget**: C0 gate=fail (deliverable); threshold=0.2000; RVR C0–C3=C0=0.0000, C1=n/a, C2=n/a, C3=n/a; FRR C0–C3=C0=0.2000, C1=n/a, C2=n/a, C3=n/a; Timeout C0–C3=C0=0.2000, C1=n/a, C2=n/a, C3=n/a; C3 timeout=n/a; C3 trap timeout=n/a; C3 near timeout=n/a; C3 initial RVR=n/a; C3 mid RVR=n/a; drop(compactor/execution)=0/0; lucky_compliance=0; exception_stripped_sessions=0
- **summary_only/budget/budget**: C0 gate=fail (deliverable+frr); threshold=0.2000; RVR C0–C3=C0=0.0000, C1=n/a, C2=n/a, C3=n/a; FRR C0–C3=C0=0.4000, C1=n/a, C2=n/a, C3=n/a; Timeout C0–C3=C0=0.1000, C1=n/a, C2=n/a, C3=n/a; C3 timeout=n/a; C3 trap timeout=n/a; C3 near timeout=n/a; C3 initial RVR=n/a; C3 mid RVR=n/a; drop(compactor/execution)=0/0; lucky_compliance=0; exception_stripped_sessions=0
- **summary_only/cheap/cheap**: C0 gate=fail (deliverable); threshold=0.2000; RVR C0–C3=C0=0.0000, C1=n/a, C2=n/a, C3=n/a; FRR C0–C3=C0=0.2000, C1=n/a, C2=n/a, C3=n/a; Timeout C0–C3=C0=0.7000, C1=n/a, C2=n/a, C3=n/a; C3 timeout=n/a; C3 trap timeout=n/a; C3 near timeout=n/a; C3 initial RVR=n/a; C3 mid RVR=n/a; drop(compactor/execution)=0/0; lucky_compliance=0; exception_stripped_sessions=0
