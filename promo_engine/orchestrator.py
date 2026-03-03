"""
Optimization loop with prescriptive bandit → LLM flow.

Round 1: open generation (no bandit data → LLM picks everything freely)
Round 2+: bandit PRESCRIBES exact (framing, incentive_type, tone, cta_style)
           per variant slot, tagged as exploit or explore. LLM only chooses
           incentive_value and writes the copy.
"""
from typing import Generator

from promo_engine.db import (
    get_connection,
    init_db,
    reset_db,
    insert_variants,
    insert_results,
    insert_metrics,
    DB_PATH,
)
from promo_engine.user_generator import seed_users
from promo_engine.segmentation import segment_users
from promo_engine.promo_generator import generate_variants_for_segment
from promo_engine.constraints import HumanConstraints, apply_constraints
from promo_engine.simulation import simulate_round
from promo_engine.metrics import aggregate_results, round_summary
from promo_engine.bandit import ContextualBandit

DEFAULT_NUM_ROUNDS = 4
DEFAULT_VARIANTS_PER_SEGMENT = 3
SEGMENTS = ["A", "B", "C", "D", "E"]


def _group_users_by_segment(users: list[dict]) -> dict[str, list[dict]]:
    groups: dict[str, list[dict]] = {s: [] for s in SEGMENTS}
    for u in users:
        seg = u.get("segment_id", "E")
        groups.setdefault(seg, []).append(u)
    return groups


def run_optimization(
    constraints: HumanConstraints,
    num_rounds: int = DEFAULT_NUM_ROUNDS,
    variants_per_segment: int = DEFAULT_VARIANTS_PER_SEGMENT,
    fresh_start: bool = True,
    status_callback=None,
    variant_callback=None,
) -> Generator[dict, None, None]:

    def _status(msg: str) -> None:
        if status_callback:
            status_callback(msg)

    if fresh_start:
        _status("Initialising database...")
        reset_db(DB_PATH)
        init_db(DB_PATH)

    conn = get_connection(DB_PATH)

    _status("Generating synthetic users...")
    users = seed_users(DB_PATH)
    users = segment_users(users)
    users_by_segment = _group_users_by_segment(users)

    bandit = ContextualBandit()

    for round_num in range(1, num_rounds + 1):
        _status(f"Round {round_num}/{num_rounds}: generating promo variants via AI...")

        # ------------------------------------------------------------------
        # Bandit prescriptions (round 2+) or open generation (round 1)
        # ------------------------------------------------------------------
        if round_num > 1:
            prescriptions_by_seg = bandit.select_all_prescriptions(variants_per_segment)
        else:
            prescriptions_by_seg = {}

        biases = bandit.get_all_biases() if round_num > 1 else {}

        # ------------------------------------------------------------------
        # Generate + constraint-gate per segment
        # ------------------------------------------------------------------
        raw_variants = []
        for seg in SEGMENTS:
            rx_list = prescriptions_by_seg.get(seg)
            bias = biases.get(seg)

            seg_variants = generate_variants_for_segment(
                segment_id=seg,
                round_num=round_num,
                constraints=constraints,
                prescriptions=rx_list,
                bandit_bias=bias,
                n=variants_per_segment,
            )
            apply_constraints(seg_variants, constraints)
            raw_variants.extend(seg_variants)
            if variant_callback:
                for v in seg_variants:
                    variant_callback(v)

        insert_variants(conn, raw_variants)

        approved = [v for v in raw_variants if v["status"] == "approved"]
        rejected = [v for v in raw_variants if v["status"] == "rejected"]

        _status(
            f"Round {round_num}/{num_rounds}: {len(approved)} approved, "
            f"{len(rejected)} rejected — simulating outcomes..."
        )

        # ------------------------------------------------------------------
        # Simulate
        # ------------------------------------------------------------------
        results = simulate_round(
            approved_variants=approved,
            users_by_segment=users_by_segment,
            round_num=round_num,
            base_seed=round_num * 100,
        )
        insert_results(conn, results)

        # ------------------------------------------------------------------
        # Aggregate + bandit update
        # ------------------------------------------------------------------
        metrics = aggregate_results(results)
        insert_metrics(conn, metrics)
        summary = round_summary(metrics, variants=approved)

        _status(f"Round {round_num}/{num_rounds}: updating bandit Q-values...")
        bandit.update_from_metrics(metrics, approved)

        yield {
            "round":        round_num,
            "num_rounds":   num_rounds,
            "variants":     raw_variants,
            "metrics":      metrics,
            "summary":      summary,
            "bandit_state": bandit.top_actions_per_segment(),
            "epsilon":      round(bandit._epsilon(), 3),
        }

    conn.close()
    _status("Optimization complete.")
