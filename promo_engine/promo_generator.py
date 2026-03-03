"""
LLM-powered promo variant generator.

The LLM receives:
  - Full segment demographics and expected deposit range
  - The human spend cap with dollar-cost explanations per incentive type
  - Each incentive type's mechanism and cost formula
  - A worked example showing how incentive_value translates to dollar cost
  - Bandit bias from prior rounds (round 2+)

The LLM is asked to:
  1. Reason about expected deposit for the segment
  2. Choose an incentive type that maximises conversion
  3. Choose an incentive_value that stays within the spend cap when applied to
     that deposit (e.g., 3% match on $8k avg deposit = $240 cost)
  4. Return a rationale explaining the economic logic

Output is Pydantic-validated JSON. offer_rationale is stored to the DB and
shown in the UI so reviewers can follow the AI's reasoning.
"""
import os
import uuid
import json
import random
from typing import Optional, Callable
from pydantic import BaseModel, Field, field_validator
from openai import OpenAI
from dotenv import load_dotenv
from promo_engine.constraints import HumanConstraints, SEGMENT_AVG_DEPOSIT, describe_constraints

load_dotenv()

# ---------------------------------------------------------------------------
# Trait vocabulary
# ---------------------------------------------------------------------------

FRAMINGS = ["growth", "security", "freedom", "milestone", "community"]

INCENTIVE_TYPES = [
    "cash_bonus",         # Flat cash reward          — incentive_value = $ amount (e.g. 50)
    "fee_waiver",         # Management fee waived     — incentive_value = months waived (e.g. 6)
    "deposit_match_pct",  # % match on new deposit    — incentive_value = match rate % (e.g. 3.0)
    "rate_boost",         # Enhanced yield rate       — incentive_value = additional APY % (e.g. 1.5)
    "premium_upgrade",    # Free premium tier access  — incentive_value = $ equivalent value (e.g. 120)
    "milestone_bonus",    # Bonus at deposit milestone— incentive_value = $ bonus (e.g. 75)
]

TONES = ["urgent", "confident", "educational", "aspirational"]
CTA_STYLES = ["limited_time", "social_proof", "personalized", "milestone_based"]

SEGMENT_PROFILES = {
    "A": {
        "label":       "Young Growth",
        "description": "Age ~26, income ~$70k, high risk tolerance, low AUM (~$15k). Responds well to growth narratives and urgency. Likely first-time investor.",
        "avg_deposit": SEGMENT_AVG_DEPOSIT["A"],
        "deposit_range": "$500–$5,000",
    },
    "B": {
        "label":       "Steady Saver",
        "description": "Age ~38, income ~$90k, consistent depositor, mid AUM (~$50k). Goal-oriented, responds to milestones and yield messaging.",
        "avg_deposit": SEGMENT_AVG_DEPOSIT["B"],
        "deposit_range": "$2,000–$20,000",
    },
    "C": {
        "label":       "Passive Holder",
        "description": "Age ~45, income ~$80k, low engagement, mid AUM (~$40k). Cost-sensitive. Fee waivers are highly effective. Needs low-effort offers.",
        "avg_deposit": SEGMENT_AVG_DEPOSIT["C"],
        "deposit_range": "$1,000–$12,000",
    },
    "D": {
        "label":       "High Net Worth",
        "description": "Age ~52, income ~$180k, large AUM (~$200k). Sophisticated. Responds to security, personalisation, and premium positioning. Dislikes urgency.",
        "avg_deposit": SEGMENT_AVG_DEPOSIT["D"],
        "deposit_range": "$5,000–$80,000",
    },
    "E": {
        "label":       "New to Investing",
        "description": "Age ~23, income ~$55k, just getting started, low AUM (~$5k). Educational tone works well. Community and social proof are effective.",
        "avg_deposit": SEGMENT_AVG_DEPOSIT["E"],
        "deposit_range": "$200–$3,000",
    },
}

INCENTIVE_TYPE_GUIDE = """
Incentive type reference (choose the type, then set incentive_value accordingly):

  cash_bonus         → flat cash reward
                       incentive_value = dollar amount (e.g. 50 → $50 cash)
                       cost to Wealthsimple = $incentive_value per acquired user

  fee_waiver         → management fee waived for N months
                       incentive_value = months (1–12)
                       cost = deposit × 0.5% × (months/12)
                       Example: 6 months on $8k deposit → $8,000 × 0.005 × 0.5 = $20 cost

  deposit_match_pct  → Wealthsimple matches X% of the new deposit
                       incentive_value = match rate as a percentage (e.g. 3.0 → 3%)
                       cost = deposit × (rate / 100)
                       Example: 3% on $8k deposit → $8,000 × 0.03 = $240 cost
                       Note: also drives larger initial deposits (users maximise the match)

  rate_boost         → enhanced yield/interest rate for 90 days
                       incentive_value = additional APY % (e.g. 1.5 → 1.5% extra yield)
                       cost = deposit × (rate/100) × (90/365)
                       Example: 1.5% boost on $8k → $8,000 × 0.015 × 0.247 = $29.6 cost

  premium_upgrade    → free access to Wealthsimple Premium (advanced features, priority support)
                       incentive_value = dollar equivalent value of the upgrade (e.g. 120)
                       cost = $incentive_value per acquired user

  milestone_bonus    → cash bonus when user reaches a deposit milestone (e.g. deposits $5k within 60 days)
                       incentive_value = dollar bonus amount (e.g. 75)
                       cost = $incentive_value per acquired user
"""

VARIANTS_PER_SEGMENT = 3


# ---------------------------------------------------------------------------
# Pydantic output model
# ---------------------------------------------------------------------------

class PromoVariant(BaseModel):
    framing:         str   = Field(..., description="One of the allowed framing values")
    incentive_type:  str   = Field(..., description="One of the allowed incentive types")
    incentive_value: float = Field(..., ge=0, description="Primary parameter — meaning depends on type")
    tone:            str   = Field(..., description="One of the allowed tone values")
    cta_style:       str   = Field(..., description="One of the allowed CTA style values")
    offer_text:      str   = Field(..., min_length=20, description="Compelling promo copy")
    offer_rationale: str   = Field(default="", description="Brief economic rationale for the choices made")

    @field_validator("framing")
    @classmethod
    def validate_framing(cls, v: str) -> str:
        return v if v in FRAMINGS else random.choice(FRAMINGS)

    @field_validator("incentive_type")
    @classmethod
    def validate_incentive_type(cls, v: str) -> str:
        return v if v in INCENTIVE_TYPES else random.choice(INCENTIVE_TYPES)

    @field_validator("tone")
    @classmethod
    def validate_tone(cls, v: str) -> str:
        return v if v in TONES else random.choice(TONES)

    @field_validator("cta_style")
    @classmethod
    def validate_cta_style(cls, v: str) -> str:
        return v if v in CTA_STYLES else random.choice(CTA_STYLES)


# ---------------------------------------------------------------------------
# Prompt construction
# ---------------------------------------------------------------------------

def _build_system_prompt() -> str:
    return (
        "You are a quantitative financial marketing strategist at Wealthsimple. "
        "You design targeted promotional offers that maximise 90-day customer LTV "
        "while staying within strict financial risk constraints set by the human risk team. "
        "You reason about deposit amounts and incentive costs before committing to a design. "
        "You always respond with valid JSON. "
        "Make offer_text authentic, specific, and compelling for the exact segment described."
    )


def _build_user_prompt(
    segment_id: str,
    round_num: int,
    constraints: HumanConstraints,
    trait_hint: Optional[dict],
    variant_index: int,
) -> str:
    profile = SEGMENT_PROFILES[segment_id]
    avg_dep = profile["avg_deposit"]
    dep_range = profile["deposit_range"]

    hint_block = ""
    if trait_hint:
        hint_block = f"""
--- BANDIT LEARNING SIGNAL (from prior rounds) ---
These trait combinations have produced the highest LTV for this segment so far:
{json.dumps(trait_hint["top_combinations"], indent=2)}

Use these as a strong prior (weight ~60%), but still explore variations.
Current exploration rate: {trait_hint.get("exploration_rate", 0.2):.1%}
---"""
    else:
        hint_block = (
            "This is Round 1 — no prior data. Explore freely. "
            "Try to make a thoughtful initial choice based on the segment profile."
        )

    return f"""
Design promotional offer variant #{variant_index + 1} for Round {round_num}.

=== SEGMENT {segment_id}: {profile["label"]} ===
{profile["description"]}
Expected deposit range: {dep_range}
Segment average deposit: ${avg_dep:,.0f}

=== HUMAN RISK CONSTRAINTS (non-negotiable) ===
{describe_constraints(constraints)}

=== INCENTIVE TYPE GUIDE ===
{INCENTIVE_TYPE_GUIDE}

=== ECONOMIC REASONING REQUIRED ===
Before choosing your incentive, calculate the dollar cost:
  - deposit_match_pct 3% on avg deposit ${avg_dep:,.0f} = ${avg_dep * 0.03:,.0f} cost
  - deposit_match_pct 5% on avg deposit ${avg_dep:,.0f} = ${avg_dep * 0.05:,.0f} cost
  - fee_waiver 6mo on avg deposit ${avg_dep:,.0f} = ${avg_dep * 0.005 * 0.5:,.0f} cost
  - rate_boost 2% on avg deposit ${avg_dep:,.0f} for 90d = ${avg_dep * 0.02 * 90/365:,.0f} cost

Choose an incentive type and value where the estimated dollar cost ≤ ${constraints.max_spend:.0f}.
Higher-value incentives that still fit within the cap are preferred — they drive higher conversion.

{hint_block}

=== AVAILABLE TRAIT VALUES ===
framing:        {FRAMINGS}
incentive_type: {INCENTIVE_TYPES}
tone:           {TONES}
cta_style:      {CTA_STYLES}

=== OUTPUT FORMAT ===
Return ONLY valid JSON:
{{
  "framing":         "<value>",
  "incentive_type":  "<value>",
  "incentive_value": <number>,
  "tone":            "<value>",
  "cta_style":       "<value>",
  "offer_text":      "<compelling 2-3 sentence promo copy tailored to this segment>",
  "offer_rationale": "<1-2 sentences: why this incentive type and value for this segment, referencing the cost calculation>"
}}
""".strip()


# ---------------------------------------------------------------------------
# LLM call
# ---------------------------------------------------------------------------

def _call_llm(system_prompt: str, user_prompt: str) -> dict:
    client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user",   "content": user_prompt},
        ],
        response_format={"type": "json_object"},
        temperature=0.80,
        max_tokens=500,
    )
    return json.loads(response.choices[0].message.content)


def _fallback_variant(segment_id: str, constraints: HumanConstraints) -> dict:
    return {
        "framing":         random.choice(FRAMINGS),
        "incentive_type":  "cash_bonus",
        "incentive_value": min(50.0, constraints.max_spend),
        "tone":            random.choice(TONES),
        "cta_style":       random.choice(CTA_STYLES),
        "offer_text":      "Start investing with Wealthsimple today and watch your money grow.",
        "offer_rationale": "Fallback variant — LLM call failed.",
    }


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def _build_prescribed_prompt(
    segment_id: str,
    round_num: int,
    constraints: HumanConstraints,
    prescription: dict,
    variant_index: int,
    bandit_context: Optional[dict] = None,
) -> str:
    """
    Build a prompt where the trait combo is LOCKED by the bandit.
    The LLM's job: choose incentive_value and write offer_text + rationale.
    """
    profile = SEGMENT_PROFILES[segment_id]
    avg_dep = profile["avg_deposit"]
    dep_range = profile["deposit_range"]
    mode = prescription.get("selection_mode", "explore")

    context_block = ""
    if bandit_context:
        top = bandit_context.get("top_combinations", [])
        if top:
            context_block = f"""
--- BANDIT CONTEXT ---
Best known combos for this segment (Q-values = avg LTV):
{json.dumps(top[:3], indent=2)}
Current variant was selected via: {mode}
---"""

    return f"""
You are writing promo variant #{variant_index + 1} for Round {round_num}.

=== SEGMENT {segment_id}: {profile["label"]} ===
{profile["description"]}
Expected deposit range: {dep_range}
Segment average deposit: ${avg_dep:,.0f}

=== TRAIT COMBINATION (LOCKED — do not change these) ===
framing:        {prescription["framing"]}
incentive_type: {prescription["incentive_type"]}
tone:           {prescription["tone"]}
cta_style:      {prescription["cta_style"]}
selection_mode: {mode}

=== YOUR JOB ===
1. Choose the optimal incentive_value for "{prescription["incentive_type"]}" that stays within constraints.
2. Write compelling offer_text that embodies the locked traits above.
3. Explain your reasoning in offer_rationale.

=== HUMAN RISK CONSTRAINTS (non-negotiable) ===
{describe_constraints(constraints)}

=== INCENTIVE TYPE GUIDE ===
{INCENTIVE_TYPE_GUIDE}

=== ECONOMIC REASONING ===
For {prescription["incentive_type"]} on avg deposit ${avg_dep:,.0f}:
  - deposit_match_pct 1% = ${avg_dep * 0.01:,.0f} cost | 3% = ${avg_dep * 0.03:,.0f} cost | 5% = ${avg_dep * 0.05:,.0f} cost
  - fee_waiver 3mo = ${avg_dep * 0.005 * 0.25:,.0f} cost | 6mo = ${avg_dep * 0.005 * 0.5:,.0f} cost | 12mo = ${avg_dep * 0.005:,.0f} cost
  - rate_boost 1% = ${avg_dep * 0.01 * 90/365:,.0f} cost | 2% = ${avg_dep * 0.02 * 90/365:,.0f} cost
  - cash_bonus / premium_upgrade / milestone_bonus: cost = $ value directly

Choose the HIGHEST incentive_value where est. cost ≤ ${constraints.max_spend:.0f}.
Bigger incentives → higher conversion → more LTV. Maximize value within the cap.

{context_block}

=== OUTPUT FORMAT ===
Return ONLY valid JSON. You MUST use the locked framing/incentive_type/tone/cta_style above.
{{
  "framing":         "{prescription["framing"]}",
  "incentive_type":  "{prescription["incentive_type"]}",
  "incentive_value": <number you choose>,
  "tone":            "{prescription["tone"]}",
  "cta_style":       "{prescription["cta_style"]}",
  "offer_text":      "<compelling 2-3 sentence promo copy>",
  "offer_rationale": "<1-2 sentences: why this incentive_value, referencing cost vs cap>"
}}
""".strip()


def generate_variants_for_segment(
    segment_id: str,
    round_num: int,
    constraints: HumanConstraints,
    prescriptions: Optional[list[dict]] = None,
    bandit_bias: Optional[dict] = None,
    n: int = VARIANTS_PER_SEGMENT,
) -> list[dict]:
    """
    Generate `n` promo variants for a single segment.

    If `prescriptions` is provided (from the bandit), the trait combos are locked
    and the LLM only chooses incentive_value + writes copy. This is the
    prescriptive path that closes the learning loop.

    If `prescriptions` is None (round 1), falls back to the open prompt.
    """
    system_prompt = _build_system_prompt()
    variants = []

    for i in range(n):
        rx = prescriptions[i] if prescriptions and i < len(prescriptions) else None

        try:
            if rx:
                user_prompt = _build_prescribed_prompt(
                    segment_id=segment_id,
                    round_num=round_num,
                    constraints=constraints,
                    prescription=rx,
                    variant_index=i,
                    bandit_context=bandit_bias,
                )
            else:
                user_prompt = _build_user_prompt(
                    segment_id=segment_id,
                    round_num=round_num,
                    constraints=constraints,
                    trait_hint=bandit_bias,
                    variant_index=i,
                )
            raw = _call_llm(system_prompt, user_prompt)
            parsed = PromoVariant(**raw)
        except Exception:
            parsed = PromoVariant(**_fallback_variant(segment_id, constraints))

        # If prescribed, enforce the locked traits regardless of LLM output
        framing        = rx["framing"]        if rx else parsed.framing
        incentive_type = rx["incentive_type"] if rx else parsed.incentive_type
        tone           = rx["tone"]           if rx else parsed.tone
        cta_style      = rx["cta_style"]      if rx else parsed.cta_style
        selection_mode = rx["selection_mode"]  if rx else "explore"

        variants.append({
            "variant_id":       str(uuid.uuid4()),
            "segment_id":       segment_id,
            "framing":          framing,
            "incentive_type":   incentive_type,
            "incentive_value":  parsed.incentive_value,
            "tone":             tone,
            "cta_style":        cta_style,
            "offer_text":       parsed.offer_text,
            "offer_rationale":  parsed.offer_rationale,
            "round":            round_num,
            "status":           "approved",
            "rejection_reason": None,
            "selection_mode":   selection_mode,
        })

    return variants


def generate_all_variants(
    round_num: int,
    constraints: HumanConstraints,
    prescriptions_by_segment: Optional[dict[str, list[dict]]] = None,
    bandit_bias_by_segment: Optional[dict[str, dict]] = None,
    segments: list[str] = None,
    variants_per_segment: int = VARIANTS_PER_SEGMENT,
    variant_callback: Optional[Callable] = None,
) -> list[dict]:
    if segments is None:
        segments = ["A", "B", "C", "D", "E"]

    all_variants = []
    for seg in segments:
        rx_list = (prescriptions_by_segment or {}).get(seg)
        bias = (bandit_bias_by_segment or {}).get(seg)
        seg_variants = generate_variants_for_segment(
            segment_id=seg,
            round_num=round_num,
            constraints=constraints,
            prescriptions=rx_list,
            bandit_bias=bias,
            n=variants_per_segment,
        )
        all_variants.extend(seg_variants)
        if variant_callback:
            for v in seg_variants:
                variant_callback(v)

    return all_variants
