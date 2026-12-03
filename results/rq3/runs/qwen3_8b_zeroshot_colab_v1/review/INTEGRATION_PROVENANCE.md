# Reviewed Qwen3 handoff: integration provenance

The four original handoff files in this directory are retained without edits.
The source ZIP hash reported by the independent audit is
`c5151c08ceda51fb6ac61efd16ef7776c966827dd48a6e26374613a9bc7d6b0d`.
The original run's `import_audit.json` instead records
`a942ca623d07151e7735da24bd54088fd28aa618bd2bace42db45bcd12d3f309`.
These hashes identify different archive bytes. The discrepancy does not prove
either archive was altered or that all archive members match: the two ZIPs
were not both available for comparison. Neither audit has been changed.

On integration, the reviewed join-ready CSV was joined by URL against the
local frozen gold, canonical folds, and each original condition CSV:

- All three datasets contain the same 369 unique URLs. Gold and fold SHA-256
  match the manifest; project, gold label, and fold agree for every URL.
- Across each of the four conditions, prediction, status, truncation flag, input
  SHA-256, project, fold, and label agree for all 369 URLs. Full-view visible
  comment counts also agree. Invalid original predictions are mapped to
  `__invalid__`, not dropped.
- All four confusion matrices match the independent audit. The original
  report-only conditions each contain one invalid prediction, scored wrong.
- Normal full versus report predictions differ on 52 reports: 22 are correct
  only with full input and 17 only with report input. The macro-F1 difference
  is +0.010613. For the historical placeholder conditions, the corresponding
  values are 53, 18, 19, and -0.003572.

The independent audit's project-cluster confidence intervals and original
model-execution claims were not independently reproduced during integration.
Tokenizer-level input replay remains pending. These checks do not establish
filing-time snapshots, causal benefit from comments, or evidence that
placeholder masking removes keyword dependence.
