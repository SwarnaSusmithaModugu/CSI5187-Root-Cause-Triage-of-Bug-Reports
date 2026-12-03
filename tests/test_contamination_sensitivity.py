import json
from pathlib import Path

import pandas as pd
import pytest

from scripts.contamination_sensitivity import GOLD, INVALID, classification, load_predictions, paired_interval


def test_invalid_predictions_remain_errors_in_metrics_and_bootstrap():
    truth = ["concurrency", "memory", "semantic"]
    first = pd.DataFrame({
        "url": ["a", "b", "c"], "project": ["p", "q", "r"],
        "y_true": truth, "prediction": truth,
    })
    second = first.copy()
    second.loc[0, "prediction"] = INVALID
    assert classification(truth, second.prediction)["accuracy"] == pytest.approx(2 / 3)
    assert classification(truth, second.prediction)["macro_f1"] == pytest.approx(2 / 3)
    low, high = paired_interval(first, second, seed=42, resamples=100)
    assert low < 0
    assert high <= 0


def test_paired_bootstrap_rejects_misaligned_projects():
    first = pd.DataFrame({
        "url": ["a", "b"], "project": ["p", "q"],
        "y_true": ["memory", "semantic"], "prediction": ["memory", "semantic"],
    })
    second = first.copy()
    second.loc[0, "project"] = "different"
    with pytest.raises(ValueError, match="project or truth mismatch"):
        paired_interval(first, second, seed=42, resamples=10)


def test_qwen_multinomial_bootstrap_matches_reviewed_normal_interval():
    root = Path("results/rq3/runs/qwen3_8b_zeroshot_colab_v1")
    gold = pd.read_csv(GOLD, dtype=str, keep_default_na=False)
    report = load_predictions(root / "report_normal.csv", gold)
    full = load_predictions(root / "full_normal.csv", gold)
    audit = json.loads((root / "review/QWEN3_8B_FOUR_CONDITION_INDEPENDENT_AUDIT.json").read_text())
    expected = audit["paired_with_minus_without_comments"]["normal"]["project_cluster_bootstrap_macro_f1_ci95"]
    assert paired_interval(report, full, seed=20261202, resamples=10000,
                           multinomial=True) == pytest.approx(expected)
