# Qwen3-8B Zero-Shot Root-Cause Classification — Four-Condition Results (Independently Reviewed)

## Executive summary

All four conditions have **369/369 saved predictions** across the same 369 distinct GitHub bug reports from **61 projects**. The independent audit confirmed matching gold labels, URL alignment, project-grouped canonical folds, manifest hashes, and saved evaluation metrics. The earlier `full_normal` and `full_masked` prediction files are **byte-for-byte unchanged** from the prior Qwen3 results package; the five initial report-only pilot rows were also preserved.

**Answer to the research question:** Adding archived comments yielded a *small* macro-F1 increase of **+1.06 pp** with normal inputs, but a *small* decrease of **-0.36 pp** under keyword masking. Paired project-level bootstrap confidence intervals include zero in both conditions. Therefore, **these data do not establish a consistent or reliably positive contribution from comments**. The far larger, reproducible effect in both scopes is a performance decrease from keyword masking.

## 1. Study design and reproducibility

- **Task:** predict one of `concurrency`, `memory`, or `semantic` from a bug report.
- **Model:** `Qwen/Qwen3-8B`, pinned Hugging Face commit `b968826d9c46dd6066d109eabc6255188de91218`.
- **Inference:** 4-bit NF4 (`bnb_nf4_double_fp16`), `do_sample=False`, non-thinking chat template, max 16 generated tokens; fixed zero-shot system prompt SHA-256 `d5527276d152da3f8adf54ef6bb05fd06676fe3f69930538b4a8319772a7c6c0`. No gold labels supplied to the model.
- **Dataset:** 369 reports; 61 projects; five canonical project-disjoint folds; frozen gold SHA-256 `5ae3365e515e22ceb986859cb84c65a2b1d376872bd11a804033eeebf505da8e`.
- **Input scopes:** `full` = `title` + `description_clean` + `comments_model`; `report` = `title` + `description_clean` only. Each scope was run both unmasked and with the exact original selection-keyword masker.
- **Input caps:** at most 5,000 source characters and 2,048 total chat-input tokens, counting system and user messages. Source clipping happens before token clipping.
- **Libraries recorded in manifest:** Transformers 4.57.6, PyTorch 2.14.1+cu130, pandas 2.2.3.
- **Invalid classification rule:** if output is not exactly one of the three class names, score it as `__invalid__` (incorrect). Do not silently discard that report or change the denominator.
- **Completion:** five length-selected pilot cases per condition; 364 subsequent cases for each report-only condition. Existing completed full-input predictions were not rerun.

## 2. Cohort metrics (N = 369 per condition)

| Condition | Macro-F1 | Accuracy | Correct | Valid | Truncated |
|---|---:|---:|---:|---:|---:|
| `full_normal` | 75.66% | 76.15% | 281/369 | 369/369 | 17 |
| `full_masked` | 60.07% | 61.52% | 227/369 | 369/369 | 17 |
| `report_normal` | 74.60% | 74.80% | 276/369 | 368/369 | 1 |
| `report_masked` | 60.42% | 61.79% | 228/369 | 368/369 | 1 |

In both report-only conditions, a single report (`Automattic/simplenote-android` issue 109, gold `concurrency`) generated `network` rather than a permitted label; it remains included as an error. Full-input conditions had no invalid outputs.

### Per-class F1

| Condition | concurrency | memory | semantic |
|---|---:|---:|---:|
| full_normal | 0.7686 | 0.7094 | 0.7918 |
| full_masked | 0.5743 | 0.5591 | 0.6686 |
| report_normal | 0.7215 | 0.7442 | 0.7723 |
| report_masked | 0.5567 | 0.5816 | 0.6744 |

## 3. Paired contribution-of-comments analysis

The comparison is paired by the **same URL, gold label, project, and frozen model/prompt**. The deltas below are **with comments minus without comments**. Percentage points (pp) are *not* relative percent changes.

| Masking setting | Macro-F1 delta | 95% project-cluster bootstrap CI | Accuracy delta | Full-only correct | Report-only correct | Exact McNemar p (accuracy) |
|---|---:|---:|---:|---:|---:|---:|
| normal | +1.06 pp | [-2.10 pp, +5.22 pp] | +1.36 pp | 22 | 17 | 0.522 |
| masked | -0.36 pp | [-3.87 pp, +4.13 pp] | -0.27 pp | 18 | 19 | 1.000 |

- **Normal:** 281 correct with the full fields versus 276 without comments. Predictions differed for 52 reports; **22** reports were correct only with full input and **17** only with report input.
- **Masked:** 227 correct with full fields versus 228 with report fields. Predictions differed for 53 reports; **18** were correct only with full input versus **19** only with report input.
- **Uncertainty method:** paired nonparametric bootstrap, sampling the 61 projects with replacement, **10,000** replicates, random seed `20261202`; 95% percentile intervals for macro-F1 and accuracy deltas. Clustering by project helps respect dependencies among issues from the same repository. These are exploratory uncertainty estimates, not guarantees of no effect. McNemar's exact p-values concern accuracy discordances, not macro-F1.

### Input-visibility sensitivity checks (exploratory)

- Comment characters actually survived the input caps in **251/369** full-input cases (there were 252 records with nonempty archived modeled comments before clipping). For this **251-case** subgroup, normal macro-F1 was higher with full input by **+2.62 pp**; masked macro-F1 was higher by **+1.66 pp**. These are post-hoc subgroup descriptions, *not* formal controlled treatment estimates.
- Among the **118 reports with no comment characters visible** after clipping, normal macro-F1 was **-1.83 pp** with full versus report input; masked macro-F1 was **-4.60 pp**. The full input still adds a `Comments:` section and potentially alters the prompt, even if no comment text is visible.
- The full-text conditions truncated **17/369** inputs; report-only truncated **1/369**. Thus adding comments can push portions of the title/description or comments past context limits, and differences cannot be attributed purely to additional usable information.

## 4. Masking sensitivity

- Normal versus masked macro-F1 with comments: **+15.59 pp**. Paired project-bootstrap 95% CI **[+11.81 pp, +19.99 pp]**.
- Normal versus masked macro-F1 without comments: **+14.17 pp**. Paired project-bootstrap 95% CI **[+10.90 pp, +18.34 pp]**.

Both scopes show substantially lower performance when original selection keywords are masked. This supports a keyword-cue sensitivity interpretation, not a definitive explanation of every error.

## 5. Confusion matrices


### `full_normal`

Rows are gold labels; columns are predicted `concurrency`, `memory`, `semantic`, and `invalid`.

| Actual | concurrency | memory | semantic | invalid |
|---|---:|---:|---:|---:|
| concurrency | 93 | 6 | 23 | 0 |
| memory | 21 | 72 | 28 | 0 |
| semantic | 6 | 4 | 116 | 0 |
### `full_masked`

Rows are gold labels; columns are predicted `concurrency`, `memory`, `semantic`, and `invalid`.

| Actual | concurrency | memory | semantic | invalid |
|---|---:|---:|---:|---:|
| concurrency | 58 | 9 | 55 | 0 |
| memory | 17 | 52 | 52 | 0 |
| semantic | 5 | 4 | 117 | 0 |
### `report_normal`

Rows are gold labels; columns are predicted `concurrency`, `memory`, `semantic`, and `invalid`.

| Actual | concurrency | memory | semantic | invalid |
|---|---:|---:|---:|---:|
| concurrency | 79 | 8 | 34 | 1 |
| memory | 15 | 80 | 26 | 0 |
| semantic | 3 | 6 | 117 | 0 |
### `report_masked`

Rows are gold labels; columns are predicted `concurrency`, `memory`, `semantic`, and `invalid`.

| Actual | concurrency | memory | semantic | invalid |
|---|---:|---:|---:|---:|
| concurrency | 54 | 12 | 55 | 1 |
| memory | 15 | 57 | 49 | 0 |
| semantic | 3 | 6 | 117 | 0 |

## 6. Limitations and interpretation guardrails

1. **Retrospective comments:** archived `comments_model` may contain post-filing dialogue that was not available at initial triage. Results cannot be presented as prospective early triage gains without timestamp-aware filtering.
2. **Truncation:** the full-text conditions truncated 17 records while report-only truncated one, creating a length tradeoff.
3. **The comparison is not pure “comment information only”:** full input includes a `Comments:` header even when no usable comment text is available, and truncation patterns differ. Interpret as the effect of the *full-input condition* versus the *report-only condition*, not a clean causal estimate of comment content alone.
4. **Model decoding:** the original inference call did not supply an explicit `attention_mask`; Transformers emitted a warning because pad and EOS tokens match. All results retain the same original decoding configuration for comparison. We did not silently alter or rerun inference.
5. **One invalid answer per report-only condition:** both were the same issue and remain incorrect in all metrics.
6. **Statistical uncertainty:** neither with-versus-without comments bootstrap interval excludes zero. Do not claim a statistically established benefit of including comments.
7. **Project imbalance:** issues are grouped into 61 projects, some with many more records than others, motivating the project-cluster bootstrap. Fold IDs are provenance/grouping identifiers, not a five-fold training process for this zero-shot LLM.

## 7. Reproducibility and team handoff

- The **original 14 files** from the user-provided four-condition ZIP are retained unchanged in the reviewed package, including the original Colab notebook, output CSVs/metrics/manifest, masker, lexicon, and canonical fold mapping.
- `QWEN3_8B_FOUR_CONDITION_RQ3_JOIN_READY.csv` contains one URL-keyed row per report, the gold label/project/fold and all four predictions/statuses/input-hashes for direct RQ3 integration. Any `__invalid__` field is an explicit incorrect classification, not a valid class.
- `QWEN3_8B_FOUR_CONDITION_INDEPENDENT_AUDIT.json` records original dataset/hash validation, full-file preservation checks, exact scores, confusion matrices, paired comparisons, invalid outputs, subgroup checks, and bootstrap provenance.
- **Do not substitute older** `CSI5187_Qwen3_8B_REVIEWED_PACKAGE.zip` as the final evidence; it contains only five report-only predictions in each control.

### Suggested report-ready conclusion

> On the same 369 bug reports, Qwen3-8B obtained macro-F1 of 0.7566 with title, cleaned description and archived comments, compared with 0.7460 using only title and cleaned description. Under keyword masking, the respective scores were 0.6007 and 0.6042. Adding comments therefore produced a small +0.0106 macro-F1 difference in the normal setting but a −0.0036 difference under masking. Project-cluster bootstrap intervals for both differences included zero, so the experiments do not establish that comments consistently improve root-cause triage. Since comments may be post-filing and full inputs experienced more truncation, the comparison is retrospective rather than a prospective deployment claim.
