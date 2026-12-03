import pandas as pd

from src.rq1_final import build
from src.rq1_matched_field_ablation import settings


def test_hard_field_settings_remove_only_requested_fields():
    data = pd.DataFrame({"title": ["alpha"], "description_clean": ["beta"],
                         "comments_model": ["gamma"]})
    conditions = settings()
    assert build(data, conditions["full"], "hard") == ["alpha beta gamma"]
    assert build(data, conditions["loo_description_clean"], "hard") == ["alpha gamma"]
    assert build(data, conditions["loi_comments_model"], "hard") == ["gamma"]
