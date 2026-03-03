"""
Deterministic rule-based segmentation service.
Rules are evaluated in priority order — first match wins.
This service exists as a real component that could consume live user data.
"""

# Priority-ordered rule list. Each rule is a (predicate, segment_id) tuple.
# Predicate receives a user dict and returns True/False.
_RULES = [
    # Segment D — High Net Worth: large AUM is the primary signal
    (
        lambda u: u["current_aum"] > 150_000 and u["income"] > 120_000,
        "D",
    ),
    # Segment A — Young Growth: young + high risk tolerance
    (
        lambda u: u["age"] < 30 and u["risk_score"] > 0.70,
        "A",
    ),
    # Segment C — Passive Holder: older + low engagement
    (
        lambda u: u["age"] > 40 and u["engagement_score"] < 0.40,
        "C",
    ),
    # Segment B — Steady Saver: consistent depositor in prime earning years
    (
        lambda u: u["deposit_frequency"] > 0.60 and 30 <= u["age"] <= 45,
        "B",
    ),
    # Segment E — catch-all for new / unclassified investors
    (
        lambda u: True,
        "E",
    ),
]


def assign_segment(user: dict) -> str:
    """Return the segment_id for a single user dict."""
    for predicate, segment_id in _RULES:
        if predicate(user):
            return segment_id
    return "E"


def segment_users(users: list[dict]) -> list[dict]:
    """
    Re-run segmentation on a list of user dicts.
    Returns the same list with segment_id updated in place.
    Useful for plugging real user data in later.
    """
    for user in users:
        user["segment_id"] = assign_segment(user)
    return users


def segment_summary(users: list[dict]) -> dict[str, int]:
    """Return a count of users per segment."""
    summary: dict[str, int] = {}
    for user in users:
        seg = user["segment_id"]
        summary[seg] = summary.get(seg, 0) + 1
    return summary
