import numpy as np
import pandas as pd
import pytest

from src.rq3_matched_deletion import evaluate, fold_indices


def test_fold_rejects_project_overlap():
    data = pd.DataFrame({"project": ["same", "same"], "fold_id": ["1", "2"],
                         "label": ["memory", "semantic"]})
    with pytest.raises(ValueError, match="project-overlapping"):
        fold_indices(data, 1)


def test_svm_fits_each_condition_from_its_own_text(monkeypatch):
    data = pd.DataFrame({
        "url": ["a", "b", "c", "d"], "project": ["a", "b", "c", "d"],
        "fold_id": ["2", "2", "2", "1"],
        "label": ["memory", "semantic", "concurrency", "memory"],
    })
    normal = np.array(["memory words"] * 4)
    deletion = np.array(["clean report"] * 4)
    seen = []

    class Model:
        def fit(self, inputs, labels):
            seen.append(list(inputs))
            return self

        def predict(self, inputs):
            return ["memory"] * len(inputs)

    monkeypatch.setattr("src.rq3_matched_deletion.classical_model", lambda _: Model())
    evaluate(data, "svm", {"normal": normal, "delete": deletion}, [1])
    assert seen == [["memory words"] * 3, ["clean report"] * 3]
