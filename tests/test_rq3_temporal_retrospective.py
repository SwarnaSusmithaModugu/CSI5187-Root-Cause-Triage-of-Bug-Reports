import pandas as pd

from src.rq3_temporal_retrospective import temporal_split


def test_training_excludes_commits_after_test_cutoff():
    data = pd.DataFrame({
        "url": ["a", "b", "c", "d", "e"],
        "created": pd.date_range("2020-01-01", periods=5).astype(str),
        "fix_date": ["2020-01-02", "2020-01-03", "2020-01-04", "2020-01-07", "2020-01-06"],
        "fix_date_source": ["commit"] * 5,
        "label": ["memory", "semantic", "concurrency", "memory", "semantic"],
    })
    train, unready, test, cutoff = temporal_split(data)
    assert set(train.url) == {"a", "b", "c"}
    assert set(unready.url) == {"d"}
    assert set(test.url) == {"e"}
    assert cutoff == pd.Timestamp("2020-01-05", tz="UTC")
