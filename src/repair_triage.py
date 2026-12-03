"""Deterministic clarification for a separately determined abstention."""

LABELS = frozenset({"concurrency", "memory", "semantic"})
QUESTION = "What exact steps or minimal input reproduce the issue, and what did you observe?"


def triage(candidate: str, accept: bool) -> dict:
    """Apply an existing accept/abstain decision without choosing a threshold."""
    if candidate not in LABELS:
        raise ValueError(f"Unknown candidate category: {candidate!r}")
    if not isinstance(accept, bool):
        raise TypeError("accept must be a boolean decision")
    if accept:
        return {"action": "categorize", "category": candidate, "question": None}
    return {"action": "abstain", "category": None, "question": QUESTION}
