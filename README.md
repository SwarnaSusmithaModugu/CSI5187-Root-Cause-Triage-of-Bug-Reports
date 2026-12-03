# Overview

This project investigates automated root-cause triage of software bug reports using Machine Learning (ML), Natural Language Processing (NLP), and Large Language Models (LLMs).

The goal is to understand how different information fields contribute to root-cause diagnosis, how models handle incomplete or insufficient information, and whether their predictions can be supported by identifiable diagnostic evidence. Rather than treating classification accuracy as the sole objective, the project also examines decision reliability through confidence-based selective prediction and abstention.

The project explores evidence-grounded diagnosis by investigating whether models can identify relevant diagnostic evidence, support their predictions with source-linked evidence, and improve classification when important missing information is restored.

# Research Questions

Our project investigates four research questions:

**RQ1 – Field Importance**

How important are individual bug-report fields, such as titles and descriptions, for root-cause classification?

**RQ2 – Sufficiency and Selective Abstention**

Can a model identify when a bug report contains insufficient information for a reliable diagnosis and abstain from making uncertain predictions?

**RQ3 – Model Comparison**

How do traditional machine learning approaches, few-shot learning methods, and large language models compare in root-cause classification?

**RQ4 – Evidence-Grounded Earned Diagnosis**

Can models identify decisive diagnostic evidence, faithfully support their predictions with evidence from bug reports, and improve their diagnosis when important missing information is restored?

# Dataset

The project uses the [Amadeus GitHub Bug Dataset](https://doi.org/10.5281/zenodo.3973048), which contains software bug reports and associated resolution information from open-source Java projects.

The original labelled CSV files contain 371 rows. After removing duplicate issue URLs, the gold dataset contains 369 unique, manually labelled bug reports from 61 projects, distributed across three root-cause categories:

| Root-cause category | Bug reports |
| --- | ---: |
| Concurrency | 122 |
| Memory | 121 |
| Semantic | 126 |
| **Total** | **369** |

The primary textual fields used for classification are:

- Bug report title
- Bug report description

Additional GitHub issue information and comment history are examined in separate experimental conditions, subject to data availability, temporal constraints, and leakage controls. Archived descriptions are not independently verified filing-time snapshots. Linked fixing commits are used to establish ground-truth labels and are excluded from prediction inputs.

The gold dataset (`gold_v1.csv`) and canonical project-grouped RQ3 folds (`canonical_rq3_folds.csv`) are frozen to preserve reproducibility and consistent evaluation. Derived inputs and new experimental runs are stored separately without modifying these artifacts.

# Methodology

The project is organized around four research questions:

- **RQ1 – Field Importance:** Field ablation experiments, including leave-one-out and leave-one-in analysis, selection-keyword dependence, and controlled sensitivity analysis. Keyword deletion is used to address the predictive artifact introduced by the earlier placeholder-based masking protocol.
- **RQ2 – Sufficiency and Selective Abstention:** Human annotation of diagnostic sufficiency, sufficiency classification, confidence-based selective prediction, and comparison of abstention policies using risk–coverage curves and area under the risk–coverage curve (AURC).
- **RQ3 – Model Comparison:** Comparison of classical TF-IDF classifiers, frozen sentence embeddings with logistic regression (MiniLM + LR), hybrid structural models, few-shot fine-tuning (SetFit), and zero-shot LLM inference (Qwen3-8B). Evaluation uses consistent project-grouped folds, macro-F1, per-class performance, robustness analysis, and inference cost where measured. Additional few-shot LLM and deletion-based masking experiments are part of the remaining evaluation.
- **RQ4 – Evidence-Grounded Earned Diagnosis:** Identification and evaluation of decisive diagnostic evidence, source-linked evidence faithfulness, and counterfactual information restoration. The existing restoration experiments are preserved, with structured evidence assessment and diagnostic support evaluation extending the investigation.

Completed SetFit and Qwen3-8B runs are retained for reproducibility. Results obtained with the legacy `<KW>` placeholder are treated as historical sensitivity experiments rather than definitive evidence of keyword-independent diagnostic robustness; corrected deletion-based runs are tracked separately.

The [reviewed Qwen3 handoff](results/rq3/runs/qwen3_8b_zeroshot_colab_v1/review/INTEGRATION_PROVENANCE.md) is verified against the frozen records; tokenizer replay and Qwen/SetFit deletion runs remain pending. A matched hybrid deletion sensitivity run holds the frozen code/stack indicators fixed. See [RQ3 results](docs/final/RQ3_RESULTS.md) for results and limitations.

# Team

**CSI 5187 – Software Engineering Research Project**

- Vineela (300493522)
- Swarna (300561282)
- Nidhi (300518170)
