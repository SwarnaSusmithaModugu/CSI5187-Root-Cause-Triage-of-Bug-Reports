# RQ3 Results (frozen gold, grouped OOF)

## Status

The cumulative [findings register](FINDINGS_REGISTER.md) records this
page's findings alongside their provenance, corrections, and pending work.

RQ3 uses the frozen 369-report gold dataset and grouped-by-project canonical
folds. This page separates active comparable rows from historical placeholder
runs. Invalid generations (if any) are counted as wrong for accuracy and as a
fourth prediction label for MCC where noted.

## Active result table

| Model | View | Training/test mode | n | Macro-F1 | Weighted-F1 | MCC | Accuracy | Invalid | Run ID |
|---|---|---|---:|---:|---:|---:|---:|---:|---|
| Hybrid (structural corrected) | full | grouped 5-fold OOF | 369 | 0.767437 | 0.767130 | 0.651825 | 0.766938 | 0 | `rq3_hybrid_structural_corrected_v1` |
| SetFit canonical | full | grouped 5-fold OOF | 369 | 0.797007 | 0.796849 | 0.695250 | 0.796748 | 0 | `setfit_canonical_normal_004` |
| Qwen3 8B zero-shot | full | zero-shot; canonical fold IDs for alignment | 369 | 0.756588 | 0.757098 | 0.653113* | 0.761518 | 0 | `qwen3_8b_zeroshot_colab_v1` |
| Qwen3 8B zero-shot | report | zero-shot; canonical fold IDs for alignment | 369 | 0.745975 | 0.746265 | 0.635477* | 0.747967 | 1 | `qwen3_8b_zeroshot_colab_v1` |

\* MCC uses invalid as a fourth prediction label for Qwen rows.

## Matched hybrid keyword-deletion sensitivity

The following fresh runs use the same canonical project folds, nested grouped
training, and feature policy. They use Qwen-style full-source formatting
without claiming the same tokenization or truncation. Frozen code/stack flags
are held fixed (194 and 135 positive reports respectively), while text-derived
features are recomputed. Raw code/stack content is not fed to the classifier.
The flags may preserve information correlated with deleted terms.

| Condition | n | Macro-F1 | Weighted-F1 | MCC | Accuracy | Run |
|---|---:|---:|---:|---:|---:|---|
| Normal | 369 | 0.757513 | 0.757795 | 0.639550 | 0.758808 | `rq3_hybrid_fixed_structural_v2_normal` |
| Deletion | 369 | 0.644323 | 0.644513 | 0.467891 | 0.644986 | `rq3_hybrid_fixed_structural_v2_delete` |

Deletion minus normal macro-F1 was -0.113189; an exploratory paired
project-cluster bootstrap (5,000 resamples, seed 42) gave a 95% interval of
[-0.154098, -0.062141]. Predictions differed on 109 reports: 66 were correct
only in normal and 24 only in deletion. The conditions are trained separately;
this is not an inference-only perturbation, causal estimate, or proof that
the model is free of keyword information. Normal and deletion use the same
selection-keyword presence/count feature definitions; those counts are zero in
deletion. Code and stack flags remain unchanged, while exception presence is
34 versus 29 reports. All archived fields have unverified filing-time
provenance. The historical corrected hybrid is a distinct retrospective
structural-augmentation result, not a directly interchangeable normal control.
Targeted inspection subsequently found solution-related prose in two cleaned
descriptions, so these results cannot be characterized as verified fix-free.
The [case review](FINDINGS_REGISTER.md#f-015--targeted-fix-reference-review-verified-local-text-human-review-pending)
does not establish final-fix correspondence or when the prose was added.
In the evaluation-only [three-case sensitivity](CONTAMINATION_RISKS.md#exclusion-sensitivity),
the fixed hybrid deletion-minus-normal contrast is -0.113831 on 366 reports
(95% project CI [-0.152648, -0.065863]), versus -0.113189 on the original
369. Qwen's normal full-minus-report contrast is +0.011078
([-0.020724, +0.052911]) versus +0.010613 on the original cohort. These
results do not undo possible exposure to the excluded cases in training.

The earlier `rq3_hybrid_cleaned_view_v1_smoke` outputs used a superseded
all-zero code/stack policy; they are smoke artifacts, not the final experiment.
See the [normal manifest](../../results/rq3/runs/rq3_hybrid_fixed_structural_v2_normal/manifest.json)
and [deletion manifest](../../results/rq3/runs/rq3_hybrid_fixed_structural_v2_delete/manifest.json).

## Historical placeholder runs (not headline robustness)

These are preserved for provenance only and should not be used as evidence that
selection-keyword dependence was removed:

| Model | View | n | Macro-F1 | Weighted-F1 | MCC | Accuracy | Invalid | Status |
|---|---|---:|---:|---:|---:|---:|---:|---|
| Hybrid (structural corrected) | full-masked (`<KW>`) | 369 | 0.703271 | 0.703639 | 0.558737 | 0.704607 | 0 | historical placeholder |
| SetFit canonical | full-masked (`<KW>`) | 369 | 0.791607 | 0.791999 | 0.687841 | 0.791328 | 0 | historical placeholder |
| Qwen3 8B zero-shot | full-masked (`<KW>`) | 369 | 0.600656 | 0.601505 | 0.458439* | 0.615176 | 0 | historical placeholder |
| Qwen3 8B zero-shot | report-masked (`<KW>`) | 369 | 0.604228 | 0.605050 | 0.461137* | 0.617886 | 1 | historical placeholder |

\* MCC uses invalid as a fourth prediction label.

## Reviewed paired Qwen3 comparisons and errors

The reviewed join-ready file is aligned on all 369 URLs to the original
predictions, frozen labels, projects, and canonical folds. Normal full minus
report macro-F1 is +0.010613; 22 reports were correct only in full view and
17 only in report view. The independent review reports a 95% paired
project-cluster bootstrap interval of [-0.020990, +0.052200] (10,000
resamples). The interval was not rerun here. Full view includes retrospective
comments, a section header, and different truncation; this is not a causal
estimate of comment content or a demonstrated prospective benefit.

| Normal condition | Gold class | Predicted concurrency | Predicted memory | Predicted semantic | Invalid |
|---|---|---:|---:|---:|---:|
| Full | concurrency | 93 | 6 | 23 | 0 |
| Full | memory | 21 | 72 | 28 | 0 |
| Full | semantic | 6 | 4 | 116 | 0 |
| Report | concurrency | 79 | 8 | 34 | 1 |
| Report | memory | 15 | 80 | 26 | 0 |
| Report | semantic | 3 | 6 | 117 | 0 |

Rows are gold labels. Report-only has one invalid concurrency prediction,
retained as incorrect. The largest off-diagonal count is memory predicted as
semantic in full view (28), and concurrency predicted as semantic in report
view (34). This is descriptive error coding, not a diagnosis of the model's
reasoning.
Placeholder-masked matrices and paired results are in the
[reviewed report](../../results/rq3/runs/qwen3_8b_zeroshot_colab_v1/review/QWEN3_8B_FOUR_CONDITION_RESULTS_REVIEWED.md)
and are historical, not deletion-based robustness results.

## Provenance and files

- Classical/hybrid OOF tables: `results/rq3/tables/`
- SetFit canonical outputs: `results/rq3/setfit_verified/`
- Imported Qwen3 run: `results/rq3/runs/qwen3_8b_zeroshot_colab_v1/`
  - `manifest.json` and `import_audit.json` preserved
  - `recomputed_metrics.csv` generated by import validation

Tokenizer-level replay of notebook input construction for Qwen3 is still marked
pending; import validation currently guarantees schema, identity, hash, and
metrics consistency of the recovered artifacts. The
[integration provenance](../../results/rq3/runs/qwen3_8b_zeroshot_colab_v1/review/INTEGRATION_PROVENANCE.md)
records the reviewed ZIP-hash discrepancy and the independent record checks.

## Remaining Repair V3 work

The local archived `data/raw/RUN_ml_experiment.py` is a candidate historical
baseline source (SHA-256
`adec5ad9ecc6aeb22ac5122f8ea7e9a087b4a21c3dfbeed0ea108bc49abeb8d7`);
its `InputDataCreator.py` (SHA-256
`3fa6f68210096b72f570b2b8a3a4ae12957b5183783ed118ef7fcddec0ee7624`)
constructs title plus raw issue body. The candidate uses Snowball stemming,
English stop words, a count vectorizer, TF normalization without IDF, and a
reduced SVM grid. Its exact correspondence to the paper's appendix release
has not been verified. The raw-body
historical reconstruction is blocked: the netty case's archived raw description
reproduces the added lines of a linked public patch after whitespace
normalization. See the [case review](CONTAMINATION_RISKS.md). This finding
does not establish that the accepted cleaned-input hybrid exposed those code
lines; its outputs remain unchanged.

### Cleaned historical adaptation and matched deletion results

The separately authorized cleaned-input historical adaptation preserves the
recovered feature pipeline and reduced SVM grid, but uses frozen gold and
`title` plus `description_clean`, not the original raw body. On 100
deterministically seeded unstratified 80/20 holdouts, mean weighted-F1 is
0.720582 and mean macro-F1 is 0.718297. The 2.5–97.5 percentile range across
overlapping splits is [0.643278, 0.786835] for macro-F1; it is descriptive
split variation, not a confidence interval. On the canonical grouped folds,
macro-F1 is 0.695446 (project-bootstrap 95% CI [0.656081, 0.737583]).
Full metrics, deviations and exclusion results are recorded in
[F-017](FINDINGS_REGISTER.md#f-017--cleaned-input-historical-baseline-adaptation-verified-new-runs-not-exact-replication).
Neither condition is an exact historical reproduction.

| Model, report view | Normal macro-F1 | Deletion macro-F1 | Deletion minus normal | 95% paired project CI |
|---|---:|---:|---:|---|
| Classical SVM | 0.665995 | 0.555173 | -0.110821 | [-0.145044, -0.066530] |
| MiniLM + logistic regression | 0.756124 | 0.632332 | -0.123792 | [-0.163068, -0.089622] |

These are new matched normal/deletion runs on the canonical 369 reports, not
replays of earlier differently formatted normal inputs. The
[finding](FINDINGS_REGISTER.md#f-018--matched-report-only-svm-and-minilm-deletion-verified-new-runs-exploratory-cis)
links per-condition metrics and evaluation-only three-case exclusions. Removed
evaluation rows may still have appeared in other folds' training data.

An additional [retrospective creation-time holdout](FINDINGS_REGISTER.md#f-020--creation-time-retrospective-holdout-verified-new-run-provenance-qualified)
uses 288 training and 74 later-created test reports; seven earlier reports
with later linked-commit timestamps are withheld from training. SVM and MiniLM
macro-F1 are 0.637530 and 0.757843, respectively, with paired difference
+0.120313 (project CI [0.019066, 0.218066]). There are 21 overlapping train/test
projects. Archived text and human labels are not verified to have existed at
the cutoff; this is not a prospective replay.

Qwen deletion and few-shot runs and SetFit deletion have not been completed.
The original Qwen notebook is
available in the separately supplied V1 ZIP, but tokenizer replay and a
validated new deletion notebook/run remain pending. The robustness probe and
independent human error coding also remain pending; no new annotations were
created by the hybrid repair.

For the forthcoming Qwen three-shot condition, exclude the three
[frozen risk URLs](../../results/sensitivity/contamination_exclusion_v1/excluded_urls.csv)
from demonstration selection, but retain them in the primary evaluation
cohort. Every demonstration must come from a training project, with URL and
selection rule recorded in its manifest. Integrate the teammate's zero-shot
deletion, title-only, three-shot and matched zero-shot outputs only after
alignment and provenance checks; SetFit deletion also awaits its handoff.
Few-shot deletion is not required.
