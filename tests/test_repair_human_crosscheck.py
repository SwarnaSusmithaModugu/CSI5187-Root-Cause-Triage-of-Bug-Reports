import pandas as pd
import pytest

from scripts.repair_human_crosscheck import crosscheck


def test_unresolved_counts_as_nonagreement_but_not_valid():
    inputs = pd.DataFrame({
        "url": ["a", "b", "c"], "project": ["p", "p", "q"],
        "label": ["memory", "semantic", "memory"], "kw_present": ["1", "1", "0"],
    })
    annotations = pd.DataFrame({
        "url": ["a", "b", "c"], "inferred_category": ["memory", "none", "semantic"],
    })
    summary, counts = crosscheck(inputs, annotations, draws=50)
    yes = summary.set_index("kw_present").loc["1"]
    assert (yes["n"], yes["valid"], yes["agree"]) == (2, 1, 1)
    assert yes["agreement_all"] == 0.5
    assert yes["agreement_valid"] == 1
    assert counts["n"].sum() == 3


def test_unknown_annotation_url_is_rejected():
    inputs = pd.DataFrame({
        "url": ["a"], "project": ["p"], "label": ["memory"], "kw_present": ["0"],
    })
    annotations = pd.DataFrame({"url": ["missing"], "inferred_category": ["none"]})
    with pytest.raises(ValueError, match="do not all match"):
        crosscheck(inputs, annotations)
