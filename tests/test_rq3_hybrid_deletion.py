import re

import numpy as np
import pandas as pd
import pytest

from src.repair_masking import transform
from src.rq3_hybrid_deletion import NUMERIC, assemble


def test_text_features_recomputed_and_frozen_structural_flags_held_fixed():
    pattern = re.compile(r"deadlock|WidgetException", re.I)
    description = "deadlock\n    code\nWidgetException"
    prefix = "Title: t\n\nDescription: "
    report = prefix + description
    full = report + "\n\nComments: deadlock"
    deleted_report = transform(report, pattern)
    deleted_prefix = transform(prefix, pattern)
    data = pd.DataFrame([{
        "full_text": full,
        "full_delete": transform(full, pattern),
        "description": description,
        "description_delete": deleted_report[len(deleted_prefix):],
        "n_comments_prefix": 1,
        "has_code": True,
        "has_stack": True,
        "kw_present": 99,
        "kw_count": 99,
    }])

    normal = assemble(data, "normal", pattern)
    deleted = assemble(data, "delete", pattern)
    assert list(deleted.columns) == ["text", *NUMERIC]
    assert normal.loc[0, "has_code"] == 1
    assert normal.loc[0, "has_stack"] == 1
    assert normal.loc[0, "has_exc"] == 1
    assert deleted.loc[0, "has_stack"] == 1
    assert deleted.loc[0, "has_code"] == 1
    assert deleted.loc[0, "has_exc"] == 0
    assert (normal.loc[0, "kw_present"], normal.loc[0, "kw_count"]) == (1, 3)
    assert (deleted.loc[0, "kw_present"], deleted.loc[0, "kw_count"]) == (0, 0)
    assert deleted.loc[0, "loglen"] == pytest.approx(np.log1p(len(data.loc[0, "description_delete"])))
    assert deleted.loc[0, "loglen"] < normal.loc[0, "loglen"]
    assert deleted.loc[0, "text"] == transform(full, pattern)
    assert deleted.loc[0, "n_comments"] == normal.loc[0, "n_comments"]


def test_rejects_residual_keywords_and_placeholders():
    pattern = re.compile("deadlock", re.I)
    data = pd.DataFrame([{
        "full_delete": "deadlock", "description_delete": "",
        "n_comments_prefix": 0,
    }])
    with pytest.raises(ValueError, match="selection keywords"):
        assemble(data, "delete", pattern)
    data["full_delete"] = "<KW>"
    with pytest.raises(ValueError, match="placeholder"):
        assemble(data, "delete", pattern)
