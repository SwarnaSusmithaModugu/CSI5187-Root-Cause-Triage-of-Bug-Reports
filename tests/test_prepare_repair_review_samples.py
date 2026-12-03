import pandas as pd

from scripts.prepare_repair_review_samples import choose


def test_review_sampling_is_deterministic_and_selects_only_errors():
    gold = pd.DataFrame({"url": [f"u{i:03}" for i in range(120)],
                         "project": [f"p{i}" for i in range(120)],
                         "root_cause": ["memory", "semantic", "concurrency"] * 40})
    predictions = gold.rename(columns={"root_cause": "y_true"}).copy()
    predictions["prediction"] = predictions.y_true
    predictions.loc[:9, "prediction"] = "__invalid__"
    first, errors = choose(gold, predictions)
    second, errors_again = choose(gold, predictions)
    assert first.equals(second) and errors.equals(errors_again)
    assert len(first) == 100
    assert len(errors) == 10 and errors.y_true.ne(errors.prediction).all()
