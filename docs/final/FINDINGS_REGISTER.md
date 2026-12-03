# CSI 5187 — Living Research Findings Register

**Project:** Root-Cause Triage of Bug Reports: Field Contribution and Selective Abstention

**Version:** 1.8 | **Last updated:** 2026-12-03

**Repository path:** `docs/final/FINDINGS_REGISTER.md`

**Purpose:** Maintain one cumulative record of substantive findings, methodological decisions, limitations and pending work. This is a writing and verification aid, not a replacement for run manifests, frozen artifacts or per-RQ results documentation.

## 0. Evidence status and update rules

- **Verified:** independently checked against supplied source data or prediction artifacts in this session. This verifies recorded data/results, not a fresh model run.
- **Reported:** numerical result or implementation status supplied by the team or earlier review; underlying local artifacts have not been independently checked in this session.
- **Historical:** retained for reproducibility, but not interchangeable with the current repaired protocol.
- **Pending:** not executed, not validated, or not confirmed complete. Do not cite as a result.
- **Decision:** agreed research or implementation policy, not an empirical finding.

Assign a stable finding ID to each new substantive result. Record cohort, run ID/path, comparison, metric, uncertainty, status, interpretation and limitation. Preserve prior versions and append a dated change-log entry if a claim is corrected. Update the status and source of existing findings when new evidence arrives; do not duplicate or silently overwrite historical findings. Before submission, regenerate every reported metric from registered outputs, reconcile discrepancies, and cite the corresponding paper or dataset rather than this internal log.

## 1. Approved scope and data freeze

| RQ | Approved research focus (README wording) |
|---|---|
| RQ1 — Field Importance | How important are individual bug-report fields, such as titles and descriptions, for root-cause classification? |
| RQ2 — Sufficiency and Selective Abstention | Can a model identify when a bug report contains insufficient information for a reliable diagnosis and abstain from making uncertain predictions? |
| RQ3 — Model Comparison | How do traditional machine learning approaches, few-shot learning methods, and large language models compare in root-cause classification? |
| RQ4 — Evidence-Grounded Earned Diagnosis | Can models identify decisive diagnostic evidence, faithfully support their predictions with evidence from bug reports, and improve their diagnosis when important missing information is restored? |

The original proposal had three RQs; the user confirmed subsequent professor approval of RQ4. Preserve the exact approved wording in `docs/final/FROZEN_RQS.md`. The planned RQ4-B assessment addresses evidence clauses partially; do not imply approval of every new implementation. No RQ5. Experimental freeze target: December 5; submission: December 12.

### F-001 — Frozen gold and canonical evaluation [Verified]

Amadeus GitHub Bug Dataset ([Hirsch and Hofer dataset](https://doi.org/10.5281/zenodo.3973048)). The supplied gold CSV contains 369 unique URLs, 43 columns and 61 projects; class distribution: concurrency 122, memory 121, semantic 126. The README reports 371 originally labelled rows before URL deduplication (not independently checked against the raw labelled files here). Five canonical project-disjoint folds contain 85, 69, 67, 68 and 80 reports respectively. All canonical fold URLs match the supplied gold and no project spans multiple folds.

| Frozen artifact | SHA-256 |
|---|---|
| `data/processed/gold_v1.csv` | `5ae3365e515e22ceb986859cb84c65a2b1d376872bd11a804033eeebf505da8e` |
| `results/rq3/configs/canonical_rq3_folds.csv` (canonical copy in Qwen ZIP checked) | `8b73d39e6d9125366db2a59656207d82e42fb32dd95641a7cba7ece5c62ff95c` |
| Original masker (archived Qwen `inputs/masking.py`) | `31d80171d2e173298d0a1dce838c215e96daf95df35fc517e756ab627ce3699f` |
| Original lexicon (archived Qwen `inputs/constants.py`) | `04f36a0650a84d9b9114ee04b76447c132e1cab6c3876c271ec8c75eadc0705e` |

The existing RQ4 validation and the subsequent hybrid preflight recorded all 28 registered RQ4 inputs unchanged; see [validation.json](../../results/rq4/final/validation.json). Do not regenerate gold, canonical folds, registered RQ4 inputs, old predictions or annotations. New experiments use new IDs and outputs.

### F-002 — Archived data and structural views [Verified counts; reported preprocessing/provenance]

Gold contains 194 nonempty code fields and 135 nonempty stack fields, with corresponding binary indicators (194/135 positives). Cleaning removes extracted code and stack content from the narrative; residual technical traces may remain. The cleaned description is not equivalent to the entire raw issue body. Neither raw nor cleaned archived descriptions are verified filing-time snapshots. Archived comments may be later than filing. Linked fix evidence establishes labels, not permitted predictive inputs. The three fix-reference cases initially recorded as unreviewed have now had a targeted assistant inspection; two contain solution-related prose in the cleaned description, and one contains a hypothetical reference in extracted stack text. See F-015 for case-specific qualifications. Independent human review and filing-time provenance remain pending; do not claim cleaning proves absence of leakage.

## 2. RQ1 — Field importance and selection artifacts

### F-003 — Selection-keyword predictive signal [Reported]

The prior audit reported a keyword-only baseline macro-F1 of 0.773. The gold sample was selected in part through keyword search, so lexical information can be correlated with class even without broader diagnostic evidence. Recover exact run path, feature definitions, CV protocol and prediction CSV before using the number as a headline result. Keyword terms can also be genuine diagnostic evidence; do not call the association pure spuriousness.

### F-004 — Placeholder-induced shortcut preservation [Reported; historical protocol]

Earlier audit reported a logistic regression using only `<KW>` presence/count reached 0.569 macro-F1; full-text placeholder presence by class was 78.7% concurrency, 87.6% memory and 12.7% semantic. Presence reportedly separated semantic vs other with 84.6% accuracy. SetFit was reported to predict semantic for 74% of no-placeholder reports versus 5% with placeholders, consistent with (not proof of) exploiting the marker. Recover the placeholder diagnostic outputs and folds before final writing. Historical SetFit normal/placeholder macro-F1 was reported as ~0.797/~0.792; this is not evidence of robustness to deletion.

**Interpretation:** A masking intervention may retain label-correlated information through the marker itself. This is a preprocessing-induced shortcut channel, not automatically train/test leakage. Historical masked results are preserved, excluded from the primary deletion comparison.

### F-005 — Fixed-point deletion repair [Verified at input level]

Single-pass deletion left residual matches; the earlier Colab preflight reported seven affected reports. Local repair now iterates the unchanged frozen regex to a fixed point, replacing each match by one space, rejecting empty spans and non-progressing substitution. The team reported six masking tests passed, then ten targeted tests passed after adding input-feature checks; all 369 in-memory report/full deletion keyword presence/count columns were zero. Original report diagnostics were nonzero on 187 reports. The later private `local_only/repair_inputs_hybrid_structural_fixed_v2.csv` was validated against frozen gold and folds before the F-010 runs. Preserve historical masker and lexicon; do not change the gold. Whole-source format-then-mask is required for comparable textual views; independent field masking differed on two reports. No global assumption of leakage-free inputs. Deletion may remove legitimate evidence and alter phrasing; call it a sensitivity analysis.

### F-006 — Normal full vs report-only Qwen [Verified predictions; reviewed CI]

See F-009 for the four original scores. Normal full minus report macro-F1 = **+0.010613** (+1.0613 percentage points). Reviewed paired project-cluster 95% CI [-0.020990, +0.052200] (10,000 replicates, seed 20261202; CI imported from reviewed audit, not rerun in this session). 22 reports are correct only with full fields, 17 only without; 52 predictions differ. Neither this contrast nor the historical masked counterpart establishes a consistent positive comments benefit. Full input has a different header and more truncation (17 vs 1); 251/369 have visible comment characters. This is a retrospective full-input vs report-input comparison, not a causal estimate of comment content or prospective deployment gains. Existing SVM field ablations are recorded in F-014; matched remaining methods and missing/fabricated-field robustness are not confirmed complete.

## 3. RQ2 — Diagnostic sufficiency and selective abstention

### F-007 — Confidence baseline and human study [Reported]

The [RQ2 results](RQ2_RESULTS.md) document 201 human-annotated reports from 47 projects and the same annotated OOF rows for all three rankings. AURC (lower is better): confidence 0.0897, predicted sufficiency 0.1831, sufficiency × confidence 0.0978. Confidence-minus-combined AURC was -0.0081 with reported bootstrap 95% CI [-0.0255, 0.0106]; the combined score did not improve on confidence alone. The evaluator's saved outputs are `results/rq2_oof.csv` and `results/rq2_evaluation_subset.csv`; no separate run ID is recorded. An earlier review also reports an overlap of 50 and Cohen's kappa 0.864; its precise construct remains to be verified. No post-hoc tuning to manufacture a gain. Human sufficiency is not necessarily support for the classifier's particular proposed category.

### F-008 — Human category cross-check by selection-keyword presence [Verified saved aggregates]

Source: `results/rq2/runs/repair_human_crosscheck_v1/` and the team’s updated RQ2 documentation. Join existing 201 annotations to original report-view keyword diagnostic.

| Outcome | No keyword match | Keyword match |
|---|---:|---:|
| Agrees with gold | 54 | 83 |
| Categorizable but disagrees | 9 | 11 |
| Unresolved | 36 | 8 |
| Total | 99 | 102 |
| Agreement, counting unresolved as non-agreement | 54/99 = 54.5% | 83/102 = 81.4% |
| Categorizability | 63/99 = 63.6% | 94/102 = 92.2% |
| Agreement among categorizable judgments | 54/63 = 85.7% | 83/94 = 88.3% |

Keyword-present minus keyword-absent: +26.83 pp overall agreement; +28.52 pp categorizability; +2.58 pp conditional agreement. The saved 2,000-replicate project-cluster 95% intervals for overall agreement are [0.445780, 0.627277] without and [0.728395, 0.882988] with a keyword; for agreement among categorizable judgments they are [0.770492, 0.923077] and [0.828279, 0.932603], respectively. These are individual group intervals, not a paired interval for the differences. See [summary](../../results/rq2/runs/repair_human_crosscheck_v1/summary.csv), [class breakdown](../../results/rq2/runs/repair_human_crosscheck_v1/class_counts.csv), and [manifest](../../results/rq2/runs/repair_human_crosscheck_v1/manifest.json). The larger observed gap concerns whether a category is assigned rather than conditional correctness. Do not equate categorizability with the separate binary sufficiency label or claim statistical equivalence of conditional rates. Sample is stratified; class/project composition and selection can influence results. Annotators saw reports, not independent fix-based validation of gold labels.

The separate `repair_triage` helper reportedly generates deterministic clarification when an external policy abstains. It neither selects nor calibrates the threshold; interactive or developer benefit has not been evaluated.

## 4. RQ3 — Model comparison

### F-009 — Qwen3-8B original four-condition results [Verified]

Source: `CSI5187_Qwen3_8B_ALL_FOUR_CONDITIONS.zip`, original prediction CSVs, `QWEN3_8B_FOUR_CONDITION_RQ3_JOIN_READY.csv` and reviewed audit. Fresh check of ZIP integrity, frozen source hashes, all 1,476 prediction rows, URL/label/project/fold alignment, join-ready predictions, input hashes and statuses across files, and recomputation of macro-F1/accuracy/MCC passed. This is a record-level check, not GPU replay or independent tokenizer validation.

| Condition | n | Macro-F1 | Accuracy | MCC | Invalid outputs | Status |
|---|---:|---:|---:|---:|---:|---|
| full_normal | 369 | 0.756588 | 0.761518 | 0.653113 | 0 | Verified normal |
| report_normal | 369 | 0.745975 | 0.747967 | 0.635477 | 1 | Verified normal |
| full_masked | 369 | 0.600656 | 0.615176 | 0.458439 | 0 | Historical placeholder |
| report_masked | 369 | 0.604228 | 0.617886 | 0.461137 | 1 | Historical placeholder |

Invalid predictions remain incorrect, represented by `__invalid__` for joins and multiclass MCC. Reviewed historical masked contrasts: normal minus placeholder macro-F1 +0.155932 full and +0.141746 report. Reviewed project-cluster CIs respectively [0.118062, 0.199930] and [0.108989, 0.183421]. Historical full minus report masked = -0.003572, CI [-0.038690, 0.041309]. These are not corrected deletion findings. Prompt definitions contain selection-related terms; model-specific prompt sensitivity is a limitation.

Protocol: `CSI5187_QWEN3_8B_COLAB_V1`; `Qwen/Qwen3-8B` revision `b968826d9c46dd6066d109eabc6255188de91218`; 4-bit NF4, non-thinking, deterministic, 5,000 characters / 2,048 total chat-input tokens / max 16 output tokens. Prompt SHA-256 `d5527276d152da3f8adf54ef6bb05fd06676fe3f69930538b4a8319772a7c6c0`. Original inference did not supply explicit attention mask (warning; do not silently change comparison). Model sees no training demonstrations in zero-shot; fold IDs enable matched evaluation, not zero-shot training. Real-tokenizer replay and new runs pending.

Provenance discrepancy: uploaded ZIP SHA-256 `a942ca623d07151e7735da24bd54088fd28aa618bd2bace42db45bcd12d3f309`, reviewed audit source ZIP hash `c5151c08ceda51fb6ac61efd16ef7776c966827dd48a6e26374613a9bc7d6b0d`. Record-level alignment passed; reason for different archive hashes is not established. Preserve original audit and both hashes; see integration provenance documentation. Do not claim byte-identical ZIPs.

### F-010 — Matched hybrid fixed-structural sensitivity [Verified predictions; exploratory CI]

| Condition | Run ID | n | Macro-F1 | Weighted-F1 | MCC | Accuracy |
|---|---|---:|---:|---:|---:|---:|
| Normal | rq3_hybrid_fixed_structural_v2_normal | 369 | 0.757513 | 0.757795 | 0.639550 | 0.758808 |
| Fixed-point deletion | rq3_hybrid_fixed_structural_v2_delete | 369 | 0.644323 | 0.644513 | 0.467891 | 0.644986 |

Source: [normal predictions](../../results/rq3/runs/rq3_hybrid_fixed_structural_v2_normal/predictions.csv), [normal manifest](../../results/rq3/runs/rq3_hybrid_fixed_structural_v2_normal/manifest.json), [deletion predictions](../../results/rq3/runs/rq3_hybrid_fixed_structural_v2_delete/predictions.csv), and [deletion manifest](../../results/rq3/runs/rq3_hybrid_fixed_structural_v2_delete/manifest.json). Deletion minus normal is -0.113189 macro-F1 (rounding of displayed scores yields -0.113190); exploratory paired project bootstrap 5,000 resamples, seed 42, 95% CI [-0.154098, -0.062141]. Correct counts are 280 and 238. 109 predictions differ; 66 normal-only correct and 24 deletion-only correct. Derived paired counts: 214 both correct, 65 both incorrect. The 24 improvements motivate existing error coding, not proof of misleading cues without inspection.

Matched conditions use nested grouped training and the same feature policy. Qwen-style whole-source formatting does not imply identical tokenization/truncation. Frozen code/stack flags remain 194/135 positives; no raw code/stack text enters TF-IDF. Other text-derived features are recomputed; deletion keyword counts are zero; exception presence is normal 34 vs deletion 29. Structural flags can retain correlations with deleted terms. Models trained separately, so this is sensitivity to a train-and-test input intervention conditional on fixed structural covariates, not an inference-only perturbation, causal claim or proof of removal of all shortcuts. The historical corrected hybrid (~0.767 reported previously) is not interchangeable with the fresh normal control. `rq3_hybrid_cleaned_view_v1_smoke` is superseded all-zero-code/stack smoke output, not primary evidence. The two full outputs were independently matched to 369 gold labels and canonical folds; their saved metrics and prediction hashes were checked.

### F-011 — Historical baseline source recovery [Reported; not executed]

Candidate local archived `data/raw/RUN_ml_experiment.py`, SHA-256 `adec5ad9ecc6aeb22ac5122f8ea7e9a087b4a21c3dfbeed0ea108bc49abeb8d7`; `InputDataCreator.py`, SHA-256 `3fa6f68210096b72f570b2b8a3a4ae12957b5183783ed118ef7fcddec0ee7624`. Candidate constructs title + raw issue body; Snowball stemming, English stop words, count vectorizer, TF normalization without IDF, reduced SVM grid. Exact correspondence to Hirsch–Hofer paper appendix release is unverified; neither historical nor grouped reconstruction has been run. Do not call it exact reproduction. Preserve candidate source; document differences, including raw vs cleaned text and any cohort/dedup differences. Reconstruct historical evaluation (reported random 80/20 × 100 with inner tuning), then grouped variant; use historical weighted-F1 for original comparison and macro-F1/MCC for current project. Do not replace canonical folds. Source: team’s latest Remaining Repair V3 update; original paper DOI `10.1109/ISSREW51248.2020.00067`. Verify the actual archive/configuration before treating protocol details as reproduced.

**2026-12-03 update:** The preceding paragraph preserves the earlier status. The raw-body reconstruction remains blocked, but the separately authorized cleaned-input random and grouped adaptations have now run; see F-017.

## 5. RQ4 — Earned diagnosis

### F-012 — Frozen retrospective restoration [Verified saved report, frozen]

The frozen RQ4 cohort contains 295 reports / 58 projects; primary v2 excludes `comments_model`. B0 macro-F1 is 0.598062 and B3 is 0.607874, giving B3−B0 +0.009812; the paired project-cluster 95% CI is [-0.036973, +0.049015]; 43/295 fall back to B0. The B1 ten-seed mean is 0.609321 (range 0.591361–0.630819), and full restoration is 0.627530, descriptive only. B2/B4 are supplemental; B5 and v1 targeted are invalid for policy claims. Qualified null: no statistically established improvement under the tested retrospective restoration policy. Not a verified chronological acquisition study. Do not modify the frozen cohort or substitute canonical RQ3 folds. The existing [primary table](../../results/rq4/final/table_primary.csv), [validation report](../../results/rq4/final/validation.json), and [decision](FINAL_RQ4_DECISION.md) are the sources; no finalizer was rerun for this register update.

### F-013 — Evidence-grounded packet and decision assessment [Pending]

RQ4-B target: 201 existing annotated reports, 20-report runtime/schema pilot before full generation. Use frozen OOF category and confidence; permitted archived text only; source-linked evidence, category-specific support, missing information, clarification request; fail-closed verification. Compare support judgment to human sufficiency with construct distinction and strata, source-span validity and overlap with human `evidence_span`, and matched-row evidence-veto vs confidence AURC/error at coverage. Report actual fixed-policy behavior and ranking separately. Existing annotations provide partial evidence proxies, not full entailment validation or developer usefulness. No claim of interactive benefit, improved reliability or autonomous agent before evaluation. Reuse annotations, preserve invalids, no threshold tuning on evaluation outcomes. If core P0 is late at end of Dec 4, cut/time-box RQ4-B and explicitly disclose partially unanswered evidence clauses rather than pretending RQ4 is complete. RQ4-A stays unchanged.

### F-014 — Existing RQ1 SVM field ablations [Verified saved table; historical]

The saved [RQ1 table](../../results/rq1_final.csv) reports grouped five-fold SVM macro-F1 on the 369-report gold cohort. No separate run ID was recorded; the historical producer is [rq1_final.py](../../src/rq1_final.py). Full input is 0.689154. Hard leave-one-out scores are title 0.617909, description 0.668957, and comments 0.654642; hard leave-one-in scores are title 0.618876, description 0.533202, and comments 0.441079. Length-matched scores remain in the table; their filler can carry class-correlated length information and requires further audit. The historical full placeholder-masked score is 0.667101, not a deletion result. No confidence interval is present in this table. These are conditional field interventions on retrospective inputs, not a unique-information decomposition or a validated comparison across all model families.

### F-015 — Targeted fix-reference review [Verified local text; human review pending]

On 2026-12-03, three previously flagged archived descriptions were inspected locally using their recorded source offsets. This is an assistant review, not independent human adjudication or verification against issue edit history. The private `local_only/fix_reference_review_v1.csv` retains the exact matched strings and offsets.

| Issue | Affected gold fields | Review status |
|---|---|---|
| [netty/netty#440](https://github.com/netty/netty/issues/440) | `description`, `description_clean` | The raw issue body includes all five nonblank added lines from its linked public [commit](https://github.com/netty/netty/commit/6421bd388521945329b2bffa15a4636a59ca2b49) after whitespace normalization. None of its two added lines of at least 15 non-whitespace characters occurs in `description_clean` or `comments_model`. Cleaned model text retains solution-related prose. Final-fix correctness and filing-time provenance remain unverified. |
| [grpc/grpc-java#6850](https://github.com/grpc/grpc-java/issues/6850) | `description`, `stack_text` | The match is a hypothetical statement that a bug could be fixed in Netty, not an asserted completed fix. It appears in extracted stack text, not the cleaned description; raw stack text was not supplied to the hybrid. The frozen stack-presence flag remains a structural input. |
| [google/ExoPlayer#789](https://github.com/google/ExoPlayer/issues/789) | `description`, `description_clean` | The report proposes rearranging a calculation to fix the symptom. The fix-reference prose remains in cleaned model text; the code example was removed by cleaning. Whether the proposal was the final resolution or was present at filing is unverified. |

These are three cases from 369 archived reports, not a comprehensive search for resolution information. The two cleaned descriptions demonstrate that cleaning alone did not remove all fix/solution-related prose. This does not establish that gold labels leaked, that the proposed fixes were correct, or that the archived descriptions were edited after filing. The accepted F-010 hybrid results remain unchanged and retrospective, but must not be described as verified fix-free. The user authorized continued retrospective evaluation on the unchanged archive, with an evaluation-only exclusion sensitivity analysis using the [frozen three-URL list](../../results/sensitivity/contamination_exclusion_v1/excluded_urls.csv). Separately linked fixing commits and resolution artifacts remain excluded. A strict fix-free comparison requires an adjudicated information-boundary policy; frozen gold and existing predictions must not be altered. See [contamination risks](CONTAMINATION_RISKS.md).

The raw-body historical baseline reconstruction remains **blocked** by the user's patch-overlap stop criterion: its planned input would expose the netty issue's linked patch additions. This does not imply that the accepted cleaned-input hybrid exposed those code lines, or that all other archived inputs are patch-free. No raw-body model was trained. The separately authorized cleaned-input adaptation is reported in F-017.

### F-016 — Frozen three-case exclusion sensitivity [Verified saved-prediction evaluation]

Run `contamination_exclusion_v3` evaluates the preselected three URLs without retraining, changing input data, or altering primary predictions. RQ3 and RQ2 full OOF decrease from 369 reports / 61 projects to 366 / 61, RQ2 annotations from 201 / 47 to 198 / 47, and RQ4 from 295 / 58 to 292 / 58. Each reduced cohort loses one report from each root-cause class. Full counts, source hashes and all available condition metrics appear in the [case review](CONTAMINATION_RISKS.md#exclusion-sensitivity) and [run manifest](../../results/sensitivity/contamination_exclusion_v3/manifest.json).

Fixed hybrid deletion minus normal macro-F1 changes from -0.113189 (95% project CI [-0.154098, -0.062141]) to -0.113831 ([-0.152648, -0.065863]); Qwen full minus report normal changes from +0.010613 ([-0.020990, +0.052200]) to +0.011078 ([-0.020724, +0.052911]). RQ2 confidence minus combined AURC changes from -0.008115 ([-0.025497, +0.010602]) to -0.007322 ([-0.025290, +0.012138]); insufficient minus sufficient error rate changes from +0.153445 ([-0.021510, +0.382430]) to +0.162338 ([-0.016689, +0.394376]). RQ4 B3 minus B0 macro-F1 changes from +0.009812 ([-0.036973, +0.049015]) to +0.010099 ([-0.037004, +0.049735]). The qualitative conclusions do not change, but this is not proof of absent contamination: training-fold exposure and other unreviewed archive content remain possible. The Qwen original intervals, hybrid and RQ4 original intervals, and RQ2 original error-rate interval reconcile with their existing reports; invalid Qwen predictions remain incorrect.

The preliminary v1/v2 sensitivity outputs are retained but are not the final result: v1 did not reproduce the reviewed Qwen sampling sequence, and v2 omitted the RQ2 group-error contrast. RQ1/classical cases without URL-keyed condition-level predictions cannot be safely evaluated by positional or label-only alignment. Independent case review remains pending.

### F-017 — Cleaned-input historical baseline adaptation [Verified new runs; not exact replication]

On the frozen 369-report cohort, [random100](../../results/rq3/runs/hirsch_cleaned_random100_v1/manifest.json) produced 100 unstratified 80/20 holdouts, 74 test reports per split. Mean weighted-F1 is 0.720582, macro-F1 0.718297, MCC 0.582147, accuracy 0.719189; mean class F1 is 0.728891 concurrency, 0.756374 memory and 0.669627 semantic. The empirical 2.5–97.5 percentiles across overlapping splits are [0.638854, 0.791594] for weighted-F1 and [0.643278, 0.786835] for macro-F1; these describe split variation, not confidence intervals. The separate [grouped run](../../results/rq3/runs/hirsch_cleaned_grouped_v1/manifest.json) uses canonical project folds: weighted-F1 0.695155, macro-F1 0.695446, MCC 0.543611, accuracy 0.693767, and class F1 0.672340 / 0.735426 / 0.678571. Its exploratory 2,000-replicate project-bootstrap 95% macro-F1 interval is [0.656081, 0.737583].

The [source adaptation](../../src/hirsch_cleaned_adaptation.py) preserves the recovered Snowball analyzer, sklearn English stop-word removal, unigram/bigram count features, L2 TF without IDF, SVM C=1 / two loss functions and five-fold accuracy-scored tuning. The original source stems generated n-grams as whole strings. Historical inputs were title plus raw body and the source's cohort selection differs; this adaptation uses title plus cleaned description and frozen gold, deterministic seeds 0–99 instead of `random_state=None`, and current library versions. The recovered script's main loop runs nine iterations; 100 is the paper-reported protocol, not a claim that this source ran 100. Grouped tuning uses project-separated inner folds rather than the recovered random-row inner protocol. Published appendix correspondence remains unverified. These are retrospective adaptations, not exact replications.

The [evaluation-only sensitivity](../../results/sensitivity/hirsch_cleaned_exclusion_v1/summary.json) retains split identifiers and excludes the three URLs only from each test split: grouped macro-F1 0.695804 (95% project CI [0.655924, 0.739269]); random mean macro-F1 0.718744, with 71–74 reports per reduced test split. Training exposure is unchanged.

### F-018 — Matched report-only SVM and MiniLM deletion [Verified new runs; exploratory CIs]

The [SVM](../../results/rq3/runs/rq3_svm_report_delete_v1/manifest.json) and [MiniLM](../../results/rq3/runs/rq3_minilm_report_delete_v1/manifest.json) each use the same 369 URLs, canonical project folds and separately trained normal/deletion conditions. Their report text is Qwen-style title/cleaned-description formatting, with fixed-point deletion after formatting; MiniLM uses its locally cached recorded revision and separate normalized embeddings for each condition. Fresh normal controls were necessary because the earlier SVM and RQ2 MiniLM use different input constructions. SVM reuses the existing RQ3 classical TF-IDF/LinearSVC configuration; MiniLM uses the existing RQ2 balanced logistic regression settings.

SVM normal/deletion macro-F1 is 0.665995 / 0.555173; deletion minus normal is -0.110821 (paired project-cluster 95% CI [-0.145044, -0.066530]). MiniLM normal/deletion macro-F1 is 0.756124 / 0.632332; delta -0.123792 ([-0.163068, -0.089622]). The respective reduced-cohort deltas are -0.108711 ([-0.141133, -0.067140]) and -0.124905 ([-0.164223, -0.090620]); see [SVM sensitivity](../../results/sensitivity/rq3_svm_report_delete_v1_exclusion_v1/paired_macro_f1.csv) and [MiniLM sensitivity](../../results/sensitivity/rq3_minilm_report_delete_v1_exclusion_v1/paired_macro_f1.csv). These are train-and-test text interventions on retrospective reports, not evidence that the models are free of shortcuts. Evaluation-only exclusion cannot undo training exposure. The accepted F-010 hybrid was not rerun.

### F-019 — Canonical hard field ablations [Verified new runs; exploratory CIs]

Runs [SVM](../../results/rq1/runs/rq1_svm_hard_canonical_v1/manifest.json) and [MiniLM](../../results/rq1/runs/rq1_minilm_hard_canonical_v1/manifest.json) use all 369 reports, canonical project folds, and the same hard full / leave-one-out / leave-one-in field construction. Seven SVM macro-F1 values reproduce F-014's historical table; the new URL-keyed predictions permit paired uncertainty. Full / no-title / no-description / no-comments macro-F1 is 0.689154 / 0.617909 / 0.668957 / 0.654642 for SVM and 0.769432 / 0.704568 / 0.739566 / 0.758440 for MiniLM. No-title minus full is -0.071245 (paired project 95% CI [-0.103519, -0.031954]) for SVM and -0.064863 ([-0.116198, -0.023939]) for MiniLM. Other intervals and single-field scores are in [SVM](../../results/sensitivity/rq1_svm_hard_canonical_v1_exclusion_v1/paired_macro_f1.csv) and [MiniLM](../../results/sensitivity/rq1_minilm_hard_canonical_v1_exclusion_v1/paired_macro_f1.csv) sensitivity outputs.

On the 366-report evaluation-only cohort the no-title deltas are -0.068661 ([-0.100797, -0.031516]) and -0.065278 ([-0.116678, -0.024055]), respectively. Removing evaluation cases does not remove training exposure. These are exploratory conditional field-removal contrasts, not a decomposition of unique information. Archived comments can postdate filing. Historical length-matched filler remains separate and can encode length; this run uses no filler.

### F-020 — Creation-time retrospective holdout [Verified new run; provenance qualified]

The [temporal run](../../results/rq3/runs/rq3_temporal_report_v1/manifest.json) sorts frozen archived creation timestamps and uses the earliest test creation timestamp, 2018-08-15 14:18:55 UTC, as cutoff. Of 295 earlier-created issues, 288 have linked-commit timestamps before cutoff and train the models; seven are withheld because their linked-commit timestamps are later. The 74 later-created reports span 30 test projects; 21 projects overlap training, and 51 test reports are from seen projects. Archived `created` values originate in the project issue files; the linked commit timestamp is not verification that a human gold label or archived text existed at cutoff. Therefore this is retrospective creation-time ordering, not a validated deployment or strict chronological replay.

On the same 74 report-only test rows, SVM macro-F1 is 0.637530 and MiniLM macro-F1 is 0.757843; MiniLM minus SVM is +0.120313 with an exploratory 5,000-replicate paired project-cluster CI [0.019066, 0.218066]. Removing the one flagged URL present in this test set leaves 73 rows and gives +0.121453 [0.019729, 0.220497]. Two flagged URLs remain among training rows: evaluation-only exclusion does not eliminate their training exposure. Full metrics and reduced outputs are in the [sensitivity run](../../results/sensitivity/rq3_temporal_report_v1_exclusion_v1/metrics.csv). This single temporal split is distinct from canonical grouped OOF evaluation.

## 6. Remaining work (status at this update)

| Priority | Task | Status / next acceptance check |
|---|---|---|
| P0 | Frozen data/fold and Qwen import | Verified from supplied artifacts; local commit status unconfirmed |
| P0 | Fixed-point mask and hybrid repair | Input checks and focused tests passed; preserve historical implementations |
| P0 | Matched hybrid normal/deletion | Full predictions and manifests verified; F-010 documents the conditional sensitivity result |
| P0 | RQ2 human category cross-check | Saved aggregates and project-cluster intervals verified; F-008 records limitations |
| P0 | Historical SVM + grouped reconstruction | Raw-body reconstruction remains blocked; cleaned-input random100 and grouped adaptations completed, F-017; exact historical source provenance unverified |
| P0 | Matched SVM/MiniLM remaining analyses | Completed report-only canonical normal/deletion runs and evaluation-only exclusions; F-018 |
| P0 | SetFit deletion | Pending; retrain on deletion inputs per fold |
| P0 | Qwen tokenizer replay / deletion / title-only | Pending; validate Colab pilot and shared masking |
| P0 | Qwen few-shot + matched zero-shot | Pending; training-project-only examples and same visible target text |
| P0 | Remaining field ablations | Hard canonical SVM/MiniLM field runs completed, F-019; historical length filler remains qualified |
| P0 | Wrong-description robustness probe | Sample frozen; replacements, independent plausibility reviews, runtime and scoring pending |
| P0 | Independent LLM error coding | Error sample frozen; two independent coders, agreement and adjudication pending |
| P0 | Temporal evaluation | Retrospective creation-time holdout completed, F-020; filing-time text and label availability unverified |
| P0 | Cost/performance tables and final statistics | Pending; actual measured latency/tokens, paired cluster uncertainty |
| P0 | RQ4-A | Preserve verified frozen report; registered-input checks only |
| Time-boxed RQ4 completion | RQ4-B | Pending; stop rule above |
| Post-freeze | Comprehensive src/notebook cleanup | Deferred; no cosmetic restructuring now |

Prioritize writing in parallel. Declare primary contrasts and distinguish exploratory analyses; no retrospective significance fishing. Defer silver mining, EDFW, SGDA, CEGD, new model families and multi-agent redesign. All pending work must remain explicitly pending until supported by outputs.

## 7. Candidate manuscript synthesis (conditional on final verification)

1. Root-cause prediction on the selected gold dataset is sensitive to information-field construction and selection-keyword interventions; placeholder masks can preserve predictive artifacts.
2. The human cross-check suggests that reports with selection keywords are more often categorizable; conditional agreement with gold is descriptively high in both groups. This is association, not causal evidence or independent gold validation.
3. The matched hybrid loses about 11.3 macro-F1 percentage points after deletion while holding code/stack indicators constant. Retrospective Qwen normal full vs report performance shows no detectable comments advantage. Neither result establishes keyword-independent reasoning.
4. Confidence remains a strong abstention baseline; the previous sufficiency-weighted policy and frozen retrospective restoration did not demonstrate improvements. Report nulls as findings, not failures to hide.
5. Evidence-grounded triage is a distinct output goal: showing source-linked evidence and clarifying missing information can be investigated, but useful and reliable decisions require evaluation. Do not conflate quote validity, human sufficiency, diagnostic correctness and productivity.

## 8. Change log

| Date | Revision | Changes |
|---|---|---|
| 2026-12-03 | 1.0 | Initial register consolidates gold/fold checks, verified Qwen results and ZIP discrepancy, selection/placeholder findings, fixed-point repair, corrected structural policy and fresh hybrid results, RQ2 cross-check, candidate historical baseline source, frozen RQ4-A and pending RQ4-B. Distinguishes independently checked vs team-reported results. |
| 2026-12-03 | 1.1 | Preserved the supplied 1.0 findings. Upgraded F-005, F-008, F-010 and F-012 from reported or incomplete verification to the documented input/saved-artifact checks; recorded F-008 group intervals and full F-010 artifact links. Corrected F-006's statement that field ablations were unconfirmed by adding F-014 for the saved historical SVM table; other methods remain pending. Added the RQ4 primary anchor/context values and preserved its qualified interpretation. No experiments or RQ4 finalizer were run for this documentation update. |
| 2026-12-03 | 1.2 | Added F-015 and corrected F-002's previously pending review status after targeted local inspection of three fix-reference cases. Two cleaned descriptions contain solution-related prose; the third reference is hypothetical and in extracted stack text. Human adjudication, final-fix correspondence and filing-time provenance remain unverified. The accepted hybrid results and all frozen data remain unchanged. |
| 2026-12-03 | 1.3 | Recorded the decision to continue retrospective analyses using the unchanged archive and froze the three-URL exclusion list before examining sensitivity results. The primary cohorts and existing predictions remain unchanged; exclusion results are pending and cannot address training-time contamination. |
| 2026-12-03 | 1.4 | Verified that the netty raw issue body contains all five nonblank added lines of its archive-linked public patch after whitespace normalization. Stopped the raw-body historical reconstruction under the explicit patch stop criterion; no model was trained and the accepted cleaned-input hybrid remains unchanged. |
| 2026-12-03 | 1.5 | Added F-016 with the final v3 evaluation-only three-case exclusion. Documented v1 bootstrap reconciliation and v2's omitted group contrast without overwriting either preliminary output. Original cohorts and predictions remain authoritative; exclusions cannot eliminate possible training-time exposure. |
| 2026-12-03 | 1.6 | Accepted exclusion v3 as final for prior saved predictions. Added F-017 for the separately authorized cleaned-input random and grouped baseline adaptations and F-018 for matched SVM/MiniLM deletion runs and their new evaluation-only sensitivities. The raw-body reconstruction remains blocked; no historical source or frozen result was overwritten. |
| 2026-12-03 | 1.7 | Added F-019 for canonical hard field ablations and F-020 for the separate provenance-qualified temporal holdout, both with evaluation-only exclusion results. Froze review samples for the committed robustness probe and independent error coding; no generations or judgments are claimed. |
| 2026-12-03 | 1.8 | Normalized machine-specific source-path keys in 18 newly produced manifests to repository-relative paths. Recorded original and normalized manifest hashes in [manifest path normalization](../../results/sensitivity/manifest_path_normalization_v1.json), updated dependent manifest hashes, and preserved private originals locally. Scoped Git attributes preserve required checkout line endings for new artifacts and tracked inputs. Prediction data, metric values, recorded source hashes, frozen datasets and registered RQ4 inputs were not changed. |

### Template for subsequent updates

```markdown
### F-0XX — Short descriptive title [Verified / Reported / Historical / Pending / Decision]
- Date and run ID:
- Source artifacts and hashes:
- Cohort, inputs, split, model and comparator:
- Metric, counts and uncertainty:
- Main interpretation:
- Limitations / alternative explanations:
- Impact on RQ and manuscript:
- Remaining verification:
```

Keep this file version-controlled. Update the relevant RQ results page and DATA_NOTES alongside substantive changes; add a change-log entry. Do not place raw session data, credentials, private chats or unreviewed source content in the register.
