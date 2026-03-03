"""
Variant-level metrics aggregation.
Groups simulation results by variant_id and computes stats that feed the bandit.
Now also tracks exploit-vs-explore LTV and top-percentile performance.
"""
from collections import defaultdict
import math


def aggregate_results(results: list[dict]) -> list[dict]:
    """
    Aggregate simulation result dicts into per-variant metrics.
    avg_ltv_90 is computed over ALL users assigned (not just converters).
    """
    buckets: dict[str, dict] = defaultdict(lambda: {
        "users_shown": 0,
        "conversions": 0,
        "total_deposit": 0.0,
        "total_ltv": 0.0,
        "total_revenue": 0.0,
        "total_cost": 0.0,
        "round": None,
        "variant_id": None,
    })

    for r in results:
        vid = r["variant_id"]
        b = buckets[vid]
        b["variant_id"] = vid
        b["round"] = r["round"]
        b["users_shown"] += 1
        b["conversions"] += r["converted"]
        if r["converted"]:
            b["total_deposit"] += r["deposit_amount"]
            b["total_revenue"] += r["fee_revenue"]
            b["total_cost"] += r["incentive_cost"]
        b["total_ltv"] += r["ltv_90"]

    metrics = []
    for vid, b in buckets.items():
        n = b["users_shown"]
        conversions = b["conversions"]
        metrics.append({
            "variant_id":      vid,
            "users_shown":     n,
            "conversions":     conversions,
            "conversion_rate": round(conversions / n, 4) if n > 0 else 0.0,
            "avg_deposit":     round(b["total_deposit"] / conversions, 2) if conversions > 0 else 0.0,
            "avg_ltv_90":      round(b["total_ltv"] / n, 4) if n > 0 else 0.0,
            "avg_revenue":     round(b["total_revenue"] / conversions, 2) if conversions > 0 else 0.0,
            "avg_cost":        round(b["total_cost"] / conversions, 2) if conversions > 0 else 0.0,
            "round":           b["round"],
        })

    return metrics


def round_summary(metrics: list[dict], variants: list[dict] = None) -> dict:
    """
    Compute round-level summary including:
      - mean_avg_ltv_90:   mean LTV across all variants
      - exploit_avg_ltv:   mean LTV for exploit-only variants
      - explore_avg_ltv:   mean LTV for explore-only variants
      - top_30_pct_ltv:    mean LTV of top 30% of variants by LTV
      - best/worst variant
    """
    if not metrics:
        return {}

    variant_mode_map = {}
    if variants:
        for v in variants:
            mode = v.get("selection_mode", "explore")
            variant_mode_map[v["variant_id"]] = mode

    all_ltvs = [m["avg_ltv_90"] for m in metrics]
    avg_ltv = sum(all_ltvs) / len(all_ltvs)
    total_conversions = sum(m["conversions"] for m in metrics)

    # Top 30% LTV
    sorted_ltvs = sorted(all_ltvs, reverse=True)
    top_n = max(1, math.ceil(len(sorted_ltvs) * 0.30))
    top_30_ltv = sum(sorted_ltvs[:top_n]) / top_n

    # Exploit vs explore LTV
    exploit_ltvs = [
        m["avg_ltv_90"] for m in metrics
        if variant_mode_map.get(m["variant_id"], "explore") in ("exploit", "exploit_mutated")
    ]
    explore_ltvs = [
        m["avg_ltv_90"] for m in metrics
        if variant_mode_map.get(m["variant_id"], "explore") == "explore"
    ]

    exploit_avg = round(sum(exploit_ltvs) / len(exploit_ltvs), 4) if exploit_ltvs else None
    explore_avg = round(sum(explore_ltvs) / len(explore_ltvs), 4) if explore_ltvs else None

    best = max(metrics, key=lambda m: m["avg_ltv_90"])
    worst = min(metrics, key=lambda m: m["avg_ltv_90"])

    return {
        "mean_avg_ltv_90":   round(avg_ltv, 4),
        "exploit_avg_ltv":   exploit_avg,
        "explore_avg_ltv":   explore_avg,
        "top_30_pct_ltv":    round(top_30_ltv, 4),
        "total_conversions": total_conversions,
        "variant_count":     len(metrics),
        "exploit_count":     len(exploit_ltvs),
        "explore_count":     len(explore_ltvs),
        "best_variant_id":   best["variant_id"],
        "best_ltv":          best["avg_ltv_90"],
        "worst_variant_id":  worst["variant_id"],
        "worst_ltv":         worst["avg_ltv_90"],
    }
