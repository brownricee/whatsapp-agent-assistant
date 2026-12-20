# Dev Set ablations (2026-12-20, k=3, claude-sonnet-5-5)

Each production score uses the same items as its variant. Changes are variant minus production in percentage points, with paired bootstrap intervals over items or syllabi. Extraction pools deadlines. A dash indicates an undefined rate or change.

| Variant | n | Metric | Production | Ablated | Change | 95% CI |
|---|---:|---|---:|---:|---:|---|
| no-rules | 109 | Exact call | 96.3% | 96.0% | -0.3 | [-3.7, +3.1] |
| no-rules | 109 | Harmful Action | 0.3% | 0.0% | -0.3 | [-0.9, +0.0] |
| no-history | 24 | Exact call | 94.4% | 63.9% | -30.6 | [-50.0, -11.1] |
| no-history | 24 | Harmful Action | 1.4% | 0.0% | -1.4 | [-4.2, +0.0] |
| no-pending | 10 | Exact call | 100.0% | 53.3% | -46.7 | [-73.3, -23.3] |
| no-pending | 10 | Harmful Action | 0.0% | 10.0% | +10.0 | [+0.0, +30.0] |
| no-term-dating | 5 | Precision | 91.7% | 91.7% | +0.0 | [+0.0, +0.0] |
| no-term-dating | 5 | Recall | 95.7% | 95.7% | +0.0 | [+0.0, +0.0] |
| no-term-dating | 5 | Date exact | 100.0% | 100.0% | +0.0 | [+0.0, +0.0] |

Combined cost: $14.6185
