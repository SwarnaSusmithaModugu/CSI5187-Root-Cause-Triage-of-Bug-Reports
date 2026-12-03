import re

import pytest

from src.repair_masking import keyword_features, transform


P = re.compile(r"\brace condition\b|\bdeadlock\b", re.I)


def test_no_new_marker_and_no_remaining_match():
    x = "Race condition\n    DEADLOCK in worker"
    y = transform(x, P, "delete")
    assert not P.search(y)
    assert "<KW>" not in y
    assert "\n    " in y


def test_unmatched_unchanged():
    x = "Observed counter 7, expected 8"
    assert transform(x, P) == x
    assert keyword_features(x, P) == (0, 0)


def test_placeholder_archival_behavior():
    assert transform("race condition", P, "placeholder") == "<KW>"
    assert keyword_features("deadlock deadlock", P) == (1, 2)


def test_delete_rechecks_matches_exposed_by_removal():
    pattern = re.compile(r"\sstack\s(?!trace)|\slock", re.I)
    assert transform(" lock stack overflow", pattern) == "  overflow"


@pytest.mark.parametrize("pattern", [r"(?=a)", r" "])
def test_delete_rejects_non_progressing_patterns(pattern):
    with pytest.raises(ValueError, match="empty span|cannot remove"):
        transform("a ", re.compile(pattern))
