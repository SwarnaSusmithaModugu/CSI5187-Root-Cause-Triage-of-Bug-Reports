# Archived report contamination risks

## Frozen review list — 2026-12-03

The three URLs below were selected by the pre-existing fix-reference screening
rule before the exclusion sensitivity analysis. The machine-readable list is
[excluded_urls.csv](../../results/sensitivity/contamination_exclusion_v1/excluded_urls.csv).
The list is not an exhaustive audit of the 369 reports.

| Public issue | Affected source fields | Matched passage and screening reason | Assistant review disposition |
|---|---|---|---|
| [netty/netty#440](https://github.com/netty/netty/issues/440) | `description`, `description_clean` | “I made a fix in” and “The issue seems fixed”; the raw description also contains a code example. | The archive links [commit 6421bd388521945329b2bffa15a4636a59ca2b49](https://github.com/netty/netty/commit/6421bd388521945329b2bffa15a4636a59ca2b49) as `referenced`. All five nonblank added lines of its public one-file patch occur in the raw issue body after whitespace normalization; none of its two added lines of at least 15 non-whitespace characters occurs in the cleaned description or `comments_model`. A raw-description reconstruction is blocked under the patch stop criterion. This does not independently establish final-fix correctness or when the report was edited. Human review remains pending. |
| [grpc/grpc-java#6850](https://github.com/grpc/grpc-java/issues/6850) | `description`, `stack_text` | “could be fixed in Netty” matched the screening rule in a line containing an exception name. | The text is a hypothetical proposal, not an asserted final fix. It is absent from `description_clean`; the extracted stack text is not fed to the hybrid, although its frozen stack-presence flag is. Independent human review is pending. |
| [google/ExoPlayer#789](https://github.com/google/ExoPlayer/issues/789) | `description`, `description_clean` | “This can be fixed by rearranging the calculation” matched the screening rule; the raw description also gives a code example. | A proposed solution remains in cleaned input while the code example was removed. Whether it is the actual final fixing patch or was present at filing is not verified; independent human review is pending. |

The linked-patch overlap establishes that the raw archived description
reproduces added patch lines; it does not by itself establish target-label
leakage, final-fix correctness, or post-filing edits. The accepted hybrid used
the cleaned text rather than raw code and is not rerun. All report fields
remain retrospective archived inputs and cannot be certified fix-free or as
filing-time snapshots. Separately linked fixing commits and resolution
artifacts are excluded from ordinary classification inputs.

The primary cohorts and saved predictions remain unchanged. The analysis below
excludes the three URLs only at evaluation time, without retraining or tuning;
it cannot remove any influence these reports may have had in training folds.

## Exclusion sensitivity

Run `contamination_exclusion_v3` uses the frozen list and saved predictions.
Class counts are ordered concurrency / memory / semantic:

| Evaluation cohort | Original reports / projects / class counts | Excluded reports / projects / class counts |
|---|---|---|
| RQ3 and RQ2 full OOF | 369 / 61 / 122, 121, 126 | 366 / 61 / 121, 120, 125 |
| RQ2 annotated | 201 / 47 / 67, 67, 67 | 198 / 47 / 66, 66, 66 |
| RQ4 | 295 / 58 / 98, 98, 99 | 292 / 58 / 97, 97, 98 |

| Primary comparison or metric | Original | Excluded | Change in estimate |
|---|---:|---:|---:|
| Fixed hybrid normal macro-F1 | 0.757513 | 0.760935 | +0.003422 |
| Fixed hybrid deletion macro-F1 | 0.644323 | 0.647104 | +0.002780 |
| Fixed hybrid deletion minus normal macro-F1 | -0.113189 | -0.113831 | -0.000642 |
| Qwen full minus report, normal macro-F1 | +0.010613 | +0.011078 | +0.000465 |
| RQ2 annotated root-cause macro-F1 | 0.755738 | 0.762435 | +0.006697 |
| RQ2 confidence minus combined AURC | -0.008115 | -0.007322 | +0.000793 |
| RQ2 insufficient minus sufficient error rate | +0.153445 | +0.162338 | +0.008893 |
| RQ4 B0 macro-F1 | 0.598062 | 0.597397 | -0.000664 |
| RQ4 B3 macro-F1 | 0.607874 | 0.607497 | -0.000377 |
| RQ4 B3 minus B0 macro-F1 | +0.009812 | +0.010099 | +0.000288 |

Paired project-cluster 95% intervals, original then excluded, are: fixed hybrid
[-0.154098, -0.062141] and [-0.152648, -0.065863]; Qwen normal comments
[-0.020990, +0.052200] and [-0.020724, +0.052911]; RQ2 AURC difference
[-0.025497, +0.010602] and [-0.025290, +0.012138]; RQ2 error-rate difference
[-0.021510, +0.382430] and [-0.016689, +0.394376]; RQ4 B3 minus B0
[-0.036973, +0.049015] and [-0.037004, +0.049735]. RQ4's B1 ten-seed
macro-F1 mean changed from 0.609321 (range 0.591361–0.630819) to 0.610233
(range 0.593925–0.633847); full restoration changed from 0.627530 to 0.627544.
These small evaluation-only changes do not settle the contamination risk.

[Classification metrics](../../results/sensitivity/contamination_exclusion_v3/classification_metrics.csv),
[metric changes](../../results/sensitivity/contamination_exclusion_v3/metric_changes.csv),
[paired RQ3/RQ4 intervals](../../results/sensitivity/contamination_exclusion_v3/paired_macro_f1.csv),
[RQ2 metrics](../../results/sensitivity/contamination_exclusion_v3/rq2_metrics.csv),
[RQ2 paired intervals](../../results/sensitivity/contamination_exclusion_v3/rq2_paired_aurc.csv),
[human cross-check](../../results/sensitivity/contamination_exclusion_v3/rq2_human_crosscheck.csv)
and [manifest](../../results/sensitivity/contamination_exclusion_v3/manifest.json)
contain the complete saved-output comparisons and input hashes. Qwen's invalid
predictions remain incorrect. Historical placeholder-masked comparisons remain
historical, not deletion results. RQ1/classical rows without reliably URL-keyed
condition predictions cannot safely be recomputed by matching labels alone.

Preliminary v1 used a different, distributionally valid bootstrap draw method
that did not reproduce the reviewed Qwen intervals; v2 corrected that method
but omitted the RQ2 sufficiency-group contrast. Both are retained as
non-final, incomplete analyses; use v3. Human adjudication of the three cases
and a comprehensive retrospective information-boundary review remain pending.
