import re

import pandas as pd

from scripts.build_repair_inputs import build


def test_original_keyword_diagnostics_are_separate_from_deletion_features(tmp_path):
    labels = ["concurrency"] * 122 + ["memory"] * 121 + ["semantic"] * 126
    gold = pd.DataFrame({
        "url": [f"issue-{i}" for i in range(369)],
        "project": [f"project-{i % 61}" for i in range(369)],
        "root_cause": labels,
        "title": ["deadlock"] * 369,
        "description_clean": ["ordinary description"] * 369,
        "comments_model": ["deadlock"] * 369,
        "n_comments_prefix": [1] * 369,
        "has_code": [False] * 369,
        "has_stack": [False] * 369,
        "code_text": [""] * 369,
        "stack_text": [""] * 369,
    })
    folds = gold[["url", "project"]].copy()
    folds["fold_id"] = [i % 61 % 5 + 1 for i in range(369)]
    gold_path = tmp_path / "gold.csv"
    folds_path = tmp_path / "folds.csv"
    gold.to_csv(gold_path, index=False)
    folds.to_csv(folds_path, index=False)

    result = build(gold_path, folds_path, re.compile("deadlock", re.I))

    assert result["kw_present"].eq(1).all()
    assert result["kw_count"].eq(1).all()
    for view in ("report", "full"):
        assert result[f"{view}_delete_kw_present"].eq(0).all()
        assert result[f"{view}_delete_kw_count"].eq(0).all()
        assert not result[f"{view}_delete"].str.contains("deadlock", case=False).any()
    assert result["description_delete"].eq("ordinary description").all()
