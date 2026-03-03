"""
Raw SQLite database layer.
All schema, connection management, and CRUD helpers live here.
No ORM — plain sqlite3 with parameterized queries throughout.
"""
import sqlite3
from pathlib import Path

DB_PATH = Path(__file__).parent.parent / "promo_engine.db"

# ---------------------------------------------------------------------------
# Schema
# ---------------------------------------------------------------------------

_DDL = """
CREATE TABLE IF NOT EXISTS users (
    user_id           TEXT PRIMARY KEY,
    segment_id        TEXT NOT NULL,
    age               INTEGER,
    income            REAL,
    risk_score        REAL,
    current_aum       REAL,
    deposit_frequency REAL,
    engagement_score  REAL
);

CREATE TABLE IF NOT EXISTS variants (
    variant_id       TEXT PRIMARY KEY,
    segment_id       TEXT NOT NULL,
    framing          TEXT,
    incentive_type   TEXT,
    incentive_value  REAL,
    tone             TEXT,
    cta_style        TEXT,
    offer_text       TEXT,
    offer_rationale  TEXT,
    round            INTEGER,
    status           TEXT DEFAULT 'approved',
    rejection_reason TEXT,
    selection_mode   TEXT DEFAULT 'explore'
);

CREATE TABLE IF NOT EXISTS simulation_results (
    result_id       TEXT PRIMARY KEY,
    user_id         TEXT REFERENCES users(user_id),
    variant_id      TEXT REFERENCES variants(variant_id),
    converted       INTEGER,
    deposit_amount  REAL,
    fee_revenue     REAL,
    trading_revenue REAL,
    incentive_cost  REAL,
    ltv_90          REAL,
    round           INTEGER
);

CREATE TABLE IF NOT EXISTS variant_metrics (
    variant_id      TEXT REFERENCES variants(variant_id),
    users_shown     INTEGER,
    conversions     INTEGER,
    conversion_rate REAL,
    avg_deposit     REAL,
    avg_ltv_90      REAL,
    round           INTEGER,
    PRIMARY KEY (variant_id, round)
);
"""

# ---------------------------------------------------------------------------
# Connection
# ---------------------------------------------------------------------------

def get_connection(path: Path = DB_PATH) -> sqlite3.Connection:
    conn = sqlite3.connect(str(path))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def init_db(path: Path = DB_PATH) -> None:
    """Create the SQLite file and all tables if they don't already exist."""
    with get_connection(path) as conn:
        conn.executescript(_DDL)


def reset_db(path: Path = DB_PATH) -> None:
    """Drop and recreate all tables. Used between full demo runs."""
    drop_all = """
    DROP TABLE IF EXISTS variant_metrics;
    DROP TABLE IF EXISTS simulation_results;
    DROP TABLE IF EXISTS variants;
    DROP TABLE IF EXISTS users;
    """
    with get_connection(path) as conn:
        conn.executescript(drop_all)
        conn.executescript(_DDL)


# ---------------------------------------------------------------------------
# Users
# ---------------------------------------------------------------------------

def insert_users(conn: sqlite3.Connection, rows: list[dict]) -> None:
    sql = """
    INSERT OR IGNORE INTO users
        (user_id, segment_id, age, income, risk_score,
         current_aum, deposit_frequency, engagement_score)
    VALUES
        (:user_id, :segment_id, :age, :income, :risk_score,
         :current_aum, :deposit_frequency, :engagement_score)
    """
    conn.executemany(sql, rows)
    conn.commit()


def get_all_users(conn: sqlite3.Connection) -> list[sqlite3.Row]:
    return conn.execute("SELECT * FROM users").fetchall()


def get_users_by_segment(conn: sqlite3.Connection, segment_id: str) -> list[sqlite3.Row]:
    return conn.execute(
        "SELECT * FROM users WHERE segment_id = ?", (segment_id,)
    ).fetchall()


# ---------------------------------------------------------------------------
# Variants
# ---------------------------------------------------------------------------

def insert_variants(conn: sqlite3.Connection, rows: list[dict]) -> None:
    sql = """
    INSERT OR IGNORE INTO variants
        (variant_id, segment_id, framing, incentive_type, incentive_value,
         tone, cta_style, offer_text, offer_rationale, round, status,
         rejection_reason, selection_mode)
    VALUES
        (:variant_id, :segment_id, :framing, :incentive_type, :incentive_value,
         :tone, :cta_style, :offer_text, :offer_rationale, :round, :status,
         :rejection_reason, :selection_mode)
    """
    for r in rows:
        r.setdefault("selection_mode", "explore")
    conn.executemany(sql, rows)
    conn.commit()


def get_variants_by_round(conn: sqlite3.Connection, round_num: int) -> list[sqlite3.Row]:
    return conn.execute(
        "SELECT * FROM variants WHERE round = ?", (round_num,)
    ).fetchall()


def get_approved_variants_by_round(conn: sqlite3.Connection, round_num: int) -> list[sqlite3.Row]:
    return conn.execute(
        "SELECT * FROM variants WHERE round = ? AND status = 'approved'", (round_num,)
    ).fetchall()


def get_all_variants(conn: sqlite3.Connection) -> list[sqlite3.Row]:
    return conn.execute("SELECT * FROM variants ORDER BY round, segment_id").fetchall()


# ---------------------------------------------------------------------------
# Simulation Results
# ---------------------------------------------------------------------------

def insert_results(conn: sqlite3.Connection, rows: list[dict]) -> None:
    sql = """
    INSERT OR IGNORE INTO simulation_results
        (result_id, user_id, variant_id, converted, deposit_amount,
         fee_revenue, trading_revenue, incentive_cost, ltv_90, round)
    VALUES
        (:result_id, :user_id, :variant_id, :converted, :deposit_amount,
         :fee_revenue, :trading_revenue, :incentive_cost, :ltv_90, :round)
    """
    conn.executemany(sql, rows)
    conn.commit()


def get_results_by_variant(conn: sqlite3.Connection, variant_id: str) -> list[sqlite3.Row]:
    return conn.execute(
        "SELECT * FROM simulation_results WHERE variant_id = ?", (variant_id,)
    ).fetchall()


def get_results_by_round(conn: sqlite3.Connection, round_num: int) -> list[sqlite3.Row]:
    return conn.execute(
        "SELECT * FROM simulation_results WHERE round = ?", (round_num,)
    ).fetchall()


# ---------------------------------------------------------------------------
# Variant Metrics
# ---------------------------------------------------------------------------

def insert_metrics(conn: sqlite3.Connection, rows: list[dict]) -> None:
    sql = """
    INSERT OR REPLACE INTO variant_metrics
        (variant_id, users_shown, conversions, conversion_rate,
         avg_deposit, avg_ltv_90, round)
    VALUES
        (:variant_id, :users_shown, :conversions, :conversion_rate,
         :avg_deposit, :avg_ltv_90, :round)
    """
    conn.executemany(sql, rows)
    conn.commit()


def get_metrics_by_round(conn: sqlite3.Connection, round_num: int) -> list[sqlite3.Row]:
    return conn.execute(
        """
        SELECT vm.*, v.segment_id, v.framing, v.incentive_type,
               v.incentive_value, v.tone, v.cta_style, v.status
        FROM variant_metrics vm
        JOIN variants v ON vm.variant_id = v.variant_id
        WHERE vm.round = ?
        ORDER BY vm.avg_ltv_90 DESC
        """,
        (round_num,),
    ).fetchall()


def get_avg_ltv_by_round(conn: sqlite3.Connection) -> list[sqlite3.Row]:
    """Return one row per round with the mean avg_ltv_90 across all approved variants."""
    return conn.execute(
        """
        SELECT vm.round, AVG(vm.avg_ltv_90) as mean_ltv, COUNT(*) as variant_count
        FROM variant_metrics vm
        JOIN variants v ON vm.variant_id = v.variant_id
        WHERE v.status = 'approved'
        GROUP BY vm.round
        ORDER BY vm.round
        """
    ).fetchall()


def get_all_metrics(conn: sqlite3.Connection) -> list[sqlite3.Row]:
    return conn.execute(
        """
        SELECT vm.*, v.segment_id, v.framing, v.incentive_type,
               v.incentive_value, v.tone, v.cta_style, v.status, v.offer_text,
               v.offer_rationale, v.rejection_reason
        FROM variant_metrics vm
        JOIN variants v ON vm.variant_id = v.variant_id
        ORDER BY vm.round, vm.avg_ltv_90 DESC
        """
    ).fetchall()
