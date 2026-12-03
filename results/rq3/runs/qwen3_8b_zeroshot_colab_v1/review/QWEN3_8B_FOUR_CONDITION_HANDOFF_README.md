# Qwen3-8B team handoff — all four conditions

**Send this reviewed ZIP rather than the previous two-condition package.** The exact user-supplied 14 files are included unchanged along with the independent report, audit, and URL-keyed integration CSV.

## Completed conditions

| Condition | Macro-F1 | Accuracy | Correct | Valid predictions | Truncated inputs |
|---|---:|---:|---:|---:|---:|
| `full_normal` | 75.66% | 76.15% | 281/369 | 369/369 | 17 |
| `full_masked` | 60.07% | 61.52% | 227/369 | 369/369 | 17 |
| `report_normal` | 74.60% | 74.80% | 276/369 | 368/369 | 1 |
| `report_masked` | 60.42% | 61.79% | 228/369 | 368/369 | 1 |

The key with-minus-without-comments differences: normal **+1.06 pp** macro-F1; masked **-0.36 pp**. Neither project-cluster bootstrap 95% interval excludes zero. Do not claim an established comments benefit.

## Recommended files

1. **`QWEN3_8B_FOUR_CONDITION_RESULTS_REVIEWED.md`** — main write-up, class metrics, paired comparisons, bootstrap CIs, limitations.
2. **`QWEN3_8B_FOUR_CONDITION_RQ3_JOIN_READY.csv`** — one row per bug report with all four predictions, labels, project and fold IDs.
3. **`QWEN3_8B_FOUR_CONDITION_INDEPENDENT_AUDIT.json`** — machine-readable validation and metrics.
4. **`outputs/`** — frozen raw inference CSVs, manifest and original evaluation metrics.
5. **Original notebook and `inputs/`** — reproducibility artifacts, *not* a fresh script with new modeling logic.

Original full-input predictions are **byte-identical** to prior Qwen3 results. Report-only controls reused each condition's five original pilot rows and added the remaining 364.

The ZIP deliberately excludes the full `gold_v1.csv` source dataset. The project team should join to its canonical gold dataset via `url` and verify the gold SHA in the manifest.
