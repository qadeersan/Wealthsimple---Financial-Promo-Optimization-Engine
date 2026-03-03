"""
Prescriptive epsilon-greedy contextual bandit.

Key change from the prior version: the bandit SELECTS the exact
(framing, incentive_type, tone, cta_style) tuple for each variant.
The LLM's role shrinks to writing offer_text and choosing incentive_value.

This closes the learning loop: bandit learns → bandit prescribes → LLM
obeys the prescription → simulation scores → bandit updates. No more
hoping the LLM follows a text hint.

Each selected action is tagged as "exploit" (best known Q-value) or
"explore" (random draw). The UI reports exploit-only LTV separately,
which should monotonically increase as the bandit converges.
"""
import random
from collections import defaultdict
from typing import Optional

from promo_engine.promo_generator import FRAMINGS, INCENTIVE_TYPES, TONES, CTA_STYLES

ALL_ACTIONS: list[tuple] = [
    (f, i, t, c)
    for f in FRAMINGS
    for i in INCENTIVE_TYPES
    for t in TONES
    for c in CTA_STYLES
]

SEGMENTS = ["A", "B", "C", "D", "E"]
EPSILON_INIT = 0.40
EPSILON_DECAY = 0.55


class ContextualBandit:

    def __init__(self) -> None:
        self.Q: dict[str, dict[tuple, float]] = {s: {} for s in SEGMENTS}
        self.N: dict[str, dict[tuple, int]] = {s: defaultdict(int) for s in SEGMENTS}
        self.round: int = 0

    # ------------------------------------------------------------------
    # Update
    # ------------------------------------------------------------------

    def update(self, segment_id: str, action: tuple, reward: float) -> None:
        self.N[segment_id][action] += 1
        n = self.N[segment_id][action]
        current_q = self.Q[segment_id].get(action, 0.0)
        self.Q[segment_id][action] = current_q + (reward - current_q) / n

    def update_from_metrics(self, metrics: list[dict], variants: list[dict]) -> None:
        variant_map = {v["variant_id"]: v for v in variants}
        for m in metrics:
            v = variant_map.get(m["variant_id"])
            if v is None:
                continue
            action = (v["framing"], v["incentive_type"], v["tone"], v["cta_style"])
            self.update(v["segment_id"], action, m["avg_ltv_90"])
        self.round += 1

    # ------------------------------------------------------------------
    # Prescriptive action selection
    # ------------------------------------------------------------------

    def _epsilon(self) -> float:
        return EPSILON_INIT * (EPSILON_DECAY ** self.round)

    def select_action(self, segment_id: str) -> tuple[tuple, str]:
        """
        Select one action for a segment.
        Returns (action_tuple, mode) where mode is "exploit" or "explore".
        """
        epsilon = self._epsilon()
        if random.random() < epsilon or not self.Q[segment_id]:
            return random.choice(ALL_ACTIONS), "explore"
        best = max(self.Q[segment_id], key=self.Q[segment_id].get)
        return best, "exploit"

    def select_actions_for_segment(
        self,
        segment_id: str,
        n: int,
    ) -> list[dict]:
        """
        Select `n` prescribed actions for a single segment.
        Returns a list of dicts:
        {
            "framing": ..., "incentive_type": ..., "tone": ..., "cta_style": ...,
            "selection_mode": "exploit" | "explore",
        }

        At least one action is always explore (even at low epsilon)
        to guarantee diversity. The rest follow epsilon-greedy.
        """
        prescriptions = []

        for i in range(n):
            # Force at least one explore per segment per round
            if i == n - 1 and all(p["selection_mode"] == "exploit" for p in prescriptions):
                action = random.choice(ALL_ACTIONS)
                mode = "explore"
            else:
                action, mode = self.select_action(segment_id)

            # Slight mutation on exploit: 20% chance of swapping one trait
            # to explore nearby actions without going fully random
            if mode == "exploit" and random.random() < 0.20:
                action = self._mutate_action(action)
                mode = "exploit_mutated"

            prescriptions.append({
                "framing":        action[0],
                "incentive_type": action[1],
                "tone":           action[2],
                "cta_style":      action[3],
                "selection_mode": mode,
            })

        return prescriptions

    def _mutate_action(self, action: tuple) -> tuple:
        """Swap exactly one trait dimension to a random alternative."""
        dims = [FRAMINGS, INCENTIVE_TYPES, TONES, CTA_STYLES]
        idx = random.randint(0, 3)
        new_val = random.choice(dims[idx])
        parts = list(action)
        parts[idx] = new_val
        return tuple(parts)

    def select_all_prescriptions(
        self,
        n_per_segment: int,
    ) -> dict[str, list[dict]]:
        """Select prescribed actions for all segments."""
        return {
            seg: self.select_actions_for_segment(seg, n_per_segment)
            for seg in SEGMENTS
        }

    # ------------------------------------------------------------------
    # Bias dict (still useful for the LLM prompt context)
    # ------------------------------------------------------------------

    def get_bias(self, segment_id: str, top_k: int = 2) -> Optional[dict]:
        q_seg = self.Q.get(segment_id, {})
        if not q_seg:
            return None
        sorted_actions = sorted(q_seg.items(), key=lambda x: x[1], reverse=True)
        top = sorted_actions[:top_k]
        return {
            "top_combinations": [
                {
                    "framing":        a[0],
                    "incentive_type": a[1],
                    "tone":           a[2],
                    "cta_style":      a[3],
                    "estimated_ltv":  round(q, 4),
                }
                for a, q in top
            ],
            "exploration_rate": round(self._epsilon(), 3),
        }

    def get_all_biases(self) -> dict[str, Optional[dict]]:
        return {s: self.get_bias(s) for s in SEGMENTS}

    # ------------------------------------------------------------------
    # Serialisation for UI
    # ------------------------------------------------------------------

    def q_table_as_records(self) -> list[dict]:
        records = []
        for seg, actions in self.Q.items():
            for action, q_val in actions.items():
                records.append({
                    "segment":        seg,
                    "framing":        action[0],
                    "incentive_type": action[1],
                    "tone":           action[2],
                    "cta_style":      action[3],
                    "q_value":        round(q_val, 4),
                    "n_tries":        self.N[seg][action],
                })
        return records

    def top_actions_per_segment(self, top_k: int = 3) -> dict[str, list[dict]]:
        result = {}
        for seg in SEGMENTS:
            q_seg = self.Q.get(seg, {})
            sorted_actions = sorted(q_seg.items(), key=lambda x: x[1], reverse=True)[:top_k]
            result[seg] = [
                {
                    "framing":        a[0],
                    "incentive_type": a[1],
                    "tone":           a[2],
                    "cta_style":      a[3],
                    "q_value":        round(q, 4),
                }
                for a, q in sorted_actions
            ]
        return result
