import pytest

from src.repair_triage import QUESTION, triage


def test_existing_acceptance_decision_controls_output():
    assert triage("memory", True) == {
        "action": "categorize", "category": "memory", "question": None,
    }
    assert triage("memory", False) == {
        "action": "abstain", "category": None, "question": QUESTION,
    }


def test_invalid_decisions_do_not_silently_categorize():
    with pytest.raises(ValueError, match="Unknown candidate"):
        triage("unknown", True)
    with pytest.raises(TypeError, match="boolean"):
        triage("memory", "false")
