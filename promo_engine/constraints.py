"""
Human risk boundary enforcement.

The single critical human decision: **how much are we willing to spend per
acquired customer?**  This is the max_spend parameter.  The AI cannot exceed
it.  Everything else — which offers to run, which framing to use, what LTV
to target — is the AI's job.

Why this constraint must remain human:
  The AI optimises for long-term LTV, but spend tolerance depends on cash
  runway, board targets, and risk appetite — context the model does not have.
  A human sets the ceiling; the AI works within it.
"""
from dataclasses import dataclass

SEGMENT_AVG_DEPOSIT: dict[str, float] = {
    "A": 2_000.0,
    "B": 8_000.0,
    "C": 5_000.0,
    "D": 25_000.0,
    "E": 1_000.0,
}


@dataclass
class HumanConstraints:
    max_spend: float = 200.0


def estimated_dollar_cost(
    incentive_type: str,
    incentive_value: float,
    segment_id: str,
) -> float:
    """
    Convert an (incentive_type, incentive_value) pair into an estimated dollar
    cost per acquired user.

    incentive_value semantics by type:
      cash_bonus        -> $ amount directly
      fee_waiver        -> months waived (1-12)   cost = deposit x 0.5% x months/12
      deposit_match_pct -> match rate %            cost = deposit x rate/100
      rate_boost        -> additional APY %        cost = deposit x rate/100 x 90/365
      premium_upgrade   -> $ equivalent value
      milestone_bonus   -> $ bonus at milestone
    """
    deposit = SEGMENT_AVG_DEPOSIT.get(segment_id, 2_000.0)

    if incentive_type == "fee_waiver":
        return deposit * 0.005 * (incentive_value / 12.0)
    elif incentive_type == "deposit_match_pct":
        return deposit * (incentive_value / 100.0)
    elif incentive_type == "rate_boost":
        return deposit * (incentive_value / 100.0) * (90.0 / 365.0)
    else:
        return incentive_value


def check_variant(variant: dict, constraints: HumanConstraints) -> tuple[bool, str]:
    """
    Gate a single variant against the human spend constraint.
    Returns (approved: bool, reason: str).
    """
    incentive_type  = variant.get("incentive_type", "cash_bonus")
    incentive_value = variant.get("incentive_value", 0.0) or 0.0
    segment         = variant.get("segment_id", "E")

    est_cost = estimated_dollar_cost(incentive_type, incentive_value, segment)

    if est_cost > constraints.max_spend:
        return (
            False,
            f"Est. cost ${est_cost:.0f} exceeds max spend "
            f"${constraints.max_spend:.0f} "
            f"({incentive_type} @ {incentive_value:.1f}, "
            f"seg {segment} avg deposit)",
        )

    return True, "Approved"


def apply_constraints(variants: list[dict], constraints: HumanConstraints) -> list[dict]:
    for v in variants:
        approved, reason = check_variant(v, constraints)
        v["status"] = "approved" if approved else "rejected"
        v["rejection_reason"] = None if approved else reason
    return variants


def describe_constraints(constraints: HumanConstraints) -> str:
    """Human-readable constraint description injected into LLM prompts."""
    return (
        f"  Maximum spend per acquired user: ${constraints.max_spend:.0f}\n"
        f"\n"
        f"  This is a DOLLAR COST limit. For deposit_match_pct, cost = deposit x rate%.\n"
        f"  For fee_waiver, cost = deposit x 0.5% x months/12.\n"
        f"  For rate_boost, cost = deposit x rate% x 90/365.\n"
        f"  For cash_bonus / premium_upgrade / milestone_bonus, cost = the $ value directly.\n"
        f"\n"
        f"  Do NOT generate variants whose estimated cost exceeds this limit."
    )
