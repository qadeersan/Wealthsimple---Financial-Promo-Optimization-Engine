"""
Synthetic user factory.
Generates 500 users across 5 behaviorally distinct segments.
Distributions are calibrated to produce realistic fintech user profiles.
"""
import uuid
import numpy as np
from promo_engine.db import get_connection, insert_users, DB_PATH

# ---------------------------------------------------------------------------
# Segment definitions
# ---------------------------------------------------------------------------

SEGMENTS = {
    "A": {
        "label": "Young Growth",
        "n": 100,
        "age":               {"mean": 26,     "std": 3},
        "income":            {"mean": 70_000,  "std": 10_000},
        "current_aum":       {"mean": 15_000,  "std": 8_000},
        "risk_score":        {"mean": 0.80,    "std": 0.08},
        "deposit_frequency": {"mean": 0.50,    "std": 0.15},
        "engagement_score":  {"mean": 0.70,    "std": 0.12},
        "clamps": {
            "age":               (18, 35),
            "income":            (35_000, 120_000),
            "current_aum":       (0, 60_000),
            "risk_score":        (0.5, 1.0),
            "deposit_frequency": (0.0, 1.0),
            "engagement_score":  (0.0, 1.0),
        },
    },
    "B": {
        "label": "Steady Saver",
        "n": 100,
        "age":               {"mean": 38,     "std": 5},
        "income":            {"mean": 90_000,  "std": 15_000},
        "current_aum":       {"mean": 50_000,  "std": 20_000},
        "risk_score":        {"mean": 0.50,    "std": 0.10},
        "deposit_frequency": {"mean": 0.70,    "std": 0.12},
        "engagement_score":  {"mean": 0.60,    "std": 0.12},
        "clamps": {
            "age":               (28, 50),
            "income":            (50_000, 160_000),
            "current_aum":       (5_000, 120_000),
            "risk_score":        (0.2, 0.8),
            "deposit_frequency": (0.3, 1.0),
            "engagement_score":  (0.2, 1.0),
        },
    },
    "C": {
        "label": "Passive Holder",
        "n": 100,
        "age":               {"mean": 45,     "std": 8},
        "income":            {"mean": 80_000,  "std": 20_000},
        "current_aum":       {"mean": 40_000,  "std": 15_000},
        "risk_score":        {"mean": 0.30,    "std": 0.10},
        "deposit_frequency": {"mean": 0.25,    "std": 0.12},
        "engagement_score":  {"mean": 0.28,    "std": 0.10},
        "clamps": {
            "age":               (32, 65),
            "income":            (30_000, 160_000),
            "current_aum":       (5_000, 100_000),
            "risk_score":        (0.05, 0.6),
            "deposit_frequency": (0.0, 0.6),
            "engagement_score":  (0.0, 0.5),
        },
    },
    "D": {
        "label": "High Net Worth",
        "n": 100,
        "age":               {"mean": 52,      "std": 7},
        "income":            {"mean": 180_000,  "std": 30_000},
        "current_aum":       {"mean": 200_000,  "std": 50_000},
        "risk_score":        {"mean": 0.40,     "std": 0.15},
        "deposit_frequency": {"mean": 0.45,     "std": 0.15},
        "engagement_score":  {"mean": 0.50,     "std": 0.15},
        "clamps": {
            "age":               (38, 70),
            "income":            (100_000, 500_000),
            "current_aum":       (80_000, 600_000),
            "risk_score":        (0.1, 0.8),
            "deposit_frequency": (0.1, 0.9),
            "engagement_score":  (0.1, 0.9),
        },
    },
    "E": {
        "label": "New to Investing",
        "n": 100,
        "age":               {"mean": 23,     "std": 2},
        "income":            {"mean": 55_000,  "std": 12_000},
        "current_aum":       {"mean": 5_000,   "std": 3_000},
        "risk_score":        {"mean": 0.60,    "std": 0.15},
        "deposit_frequency": {"mean": 0.30,    "std": 0.15},
        "engagement_score":  {"mean": 0.55,    "std": 0.15},
        "clamps": {
            "age":               (18, 30),
            "income":            (20_000, 100_000),
            "current_aum":       (0, 25_000),
            "risk_score":        (0.2, 1.0),
            "deposit_frequency": (0.0, 0.8),
            "engagement_score":  (0.1, 1.0),
        },
    },
}

NUMERIC_FIELDS = ["age", "income", "current_aum", "risk_score", "deposit_frequency", "engagement_score"]


def _clamp(value: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, value))


def generate_users(seed: int = 42) -> list[dict]:
    """
    Generate all 500 synthetic users.
    Returns a list of dicts ready for insert_users().
    """
    rng = np.random.default_rng(seed)
    users = []

    for seg_id, cfg in SEGMENTS.items():
        n = cfg["n"]
        for _ in range(n):
            row: dict = {
                "user_id":    str(uuid.uuid4()),
                "segment_id": seg_id,
            }
            for field in NUMERIC_FIELDS:
                raw = rng.normal(cfg[field]["mean"], cfg[field]["std"])
                lo, hi = cfg["clamps"][field]
                val = _clamp(raw, lo, hi)
                row[field] = round(int(val) if field == "age" else val, 4)
            users.append(row)

    return users


def seed_users(path=DB_PATH) -> list[dict]:
    """
    Generate users and persist them to the DB.
    Idempotent — skips insert if users already exist.
    """
    conn = get_connection(path)
    existing = conn.execute("SELECT COUNT(*) FROM users").fetchone()[0]
    if existing > 0:
        return [dict(r) for r in conn.execute("SELECT * FROM users").fetchall()]

    users = generate_users()
    insert_users(conn, users)
    conn.close()
    return users
