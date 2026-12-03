import pandas as pd
import pytest

from scripts.hirsch_sensitivity import validate


def test_rejects_prediction_with_wrong_gold_label_or_project():
    gold = pd.DataFrame({"url": ["a"], "project": ["p"], "root_cause": ["memory"]})
    predictions = pd.DataFrame({"split_id": [0], "url": ["a"], "project": ["p"],
                                "y_true": ["semantic"], "prediction": ["memory"]})
    with pytest.raises(ValueError, match="align"):
        validate(predictions, gold, "random100")
