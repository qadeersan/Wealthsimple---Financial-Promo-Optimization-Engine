"""
Wealthsimple Financial Promo Optimization Engine — Streamlit Dashboard.

Sidebar sections:
  1. Financial Risk Boundaries  — human constraints (max incentive, LTV floor, CAC cap)
  2. Optimization Parameters    — num rounds, variants per segment

Main sections:
  A. Live run feed     — real-time promo cards as each variant is generated
  B. Round results     — per-round variant tables after completion
  C. Learning viz      — LTV trend, conversion rates, bandit heatmap, epsilon decay
  D. Variant deep dive — filterable expandable promo cards with full outcomes
"""
import math
import os
import time
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
import pandas as pd
from dotenv import load_dotenv

load_dotenv()

from promo_engine.db import init_db, DB_PATH
from promo_engine.constraints import HumanConstraints
from promo_engine.orchestrator import run_optimization

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="Wealthsimple Promo Optimization Engine",
    page_icon=None,
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# CSS
# ---------------------------------------------------------------------------

st.markdown("""
<style>
  .offer-text {
      font-style: italic;
      color: #94a3b8;
      border-left: 3px solid #334155;
      padding-left: 12px;
      margin: 6px 0 10px 0;
      line-height: 1.5;
  }
  .live-variant-card {
      background: #12161f;
      border: 1px solid #1e293b;
      border-radius: 8px;
      padding: 12px 16px;
      margin-bottom: 8px;
  }
  .approved-pill {
      background: #14532d;
      color: #86efac;
      padding: 2px 10px;
      border-radius: 99px;
      font-size: 11px;
      font-weight: 700;
      margin-left: 6px;
  }
  .rejected-pill {
      background: #450a0a;
      color: #fca5a5;
      padding: 2px 10px;
      border-radius: 99px;
      font-size: 11px;
      font-weight: 700;
      margin-left: 6px;
  }
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------

st.sidebar.image(
    "https://cdn.brandfetch.io/idGd_QSOaB/theme/light/logo.svg?c=1dxbfHSJFAPEGdCLU4o5B",
    use_container_width=True,
)

# ── Section 1: Human Risk Boundary ─────────────────────────────────────────
st.sidebar.markdown("## Human Risk Boundary")
st.sidebar.markdown(
    "The one decision the AI cannot make: how much to spend acquiring a "
    "customer. You set the ceiling; the AI optimises everything within it."
)

max_spend = st.sidebar.slider(
    "Max Spend per Acquired User ($)",
    min_value=50, max_value=500, value=200, step=10,
    help=(
        "The maximum dollar cost the AI may incur per converted user. "
        "Applies to all incentive types (cash, matching, waivers, etc.) "
        "using type-aware cost estimation."
    ),
)

TOTAL_SIMULATED_USERS = 500
AVG_CONVERSION_RATE = 0.12
worst_case_budget = max_spend * TOTAL_SIMULATED_USERS
realistic_budget  = max_spend * TOTAL_SIMULATED_USERS * AVG_CONVERSION_RATE
st.sidebar.markdown(
    f"<div style='font-size:13px;color:#94a3b8;line-height:1.6;'>"
    f"<b>Full plan exposure if all {TOTAL_SIMULATED_USERS} users convert:</b> "
    f"${worst_case_budget:,.0f}<br>"
    f"<b>Realistic estimate (~{AVG_CONVERSION_RATE:.0%} avg conversion):</b> "
    f"${realistic_budget:,.0f}"
    f"</div>",
    unsafe_allow_html=True,
)

st.sidebar.divider()

# ── Section 2: Optimization Parameters ──────────────────────────────────────
st.sidebar.markdown("## Optimization Parameters")
st.sidebar.markdown(
    "Control how many rounds the bandit runs and how many promo variants it "
    "generates per user segment each round."
)

num_rounds = st.sidebar.slider(
    "Optimization Rounds",
    min_value=2, max_value=6, value=4, step=1,
    help="How many learn→generate→simulate cycles to run. More rounds = more convergence.",
)
variants_per_segment = st.sidebar.slider(
    "Variants per Segment per Round",
    min_value=1, max_value=5, value=3, step=1,
    help="How many unique promo variants the AI generates for each of the 5 user segments.",
)

total_variants_per_round = variants_per_segment * 5
st.sidebar.caption(
    f"**{total_variants_per_round} variants/round × {num_rounds} rounds = "
    f"{total_variants_per_round * num_rounds} total variants**"
)

st.sidebar.divider()
run_button = st.sidebar.button("Run Optimization", type="primary", use_container_width=True)

# ---------------------------------------------------------------------------
# Build constraints object
# ---------------------------------------------------------------------------

constraints = HumanConstraints(max_spend=float(max_spend))

# ---------------------------------------------------------------------------
# Main header
# ---------------------------------------------------------------------------

logo_col, title_col = st.columns([1, 20])
with logo_col:
    st.image(
        "https://cdn.brandfetch.io/idGd_QSOaB/w/300/h/300/theme/dark/icon.png?c=1dxbfHSJFAPEGdCLU4o5B",
        width=100,
        use_container_width=False,
    )
with title_col:
    st.markdown(
        "<h1 style='margin-bottom:4px;padding-top:8px;'>Financial Promo Optimization Engine</h1>",
        unsafe_allow_html=True,
    )
    st.markdown(
        "AI autonomously designs, tests, and optimizes financial promotions. "
        "Learns which framing maximizes 5-year acquisition LTV. "
        "Human retains authority over risk."
    )

hdr_cols = st.columns(4)
hdr_cols[0].metric("User Segments", "5")
hdr_cols[1].metric("Variants / Round", str(total_variants_per_round))
hdr_cols[2].metric("Optimization Rounds", str(num_rounds))
hdr_cols[3].metric("Total Variants", str(total_variants_per_round * num_rounds))

st.divider()

# ---------------------------------------------------------------------------
# Session state
# ---------------------------------------------------------------------------

if "round_data" not in st.session_state:
    st.session_state.round_data = []
if "num_rounds_run" not in st.session_state:
    st.session_state.num_rounds_run = 4

# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

def _esc(text: str) -> str:
    """Escape dollar signs so Streamlit doesn't render them as LaTeX."""
    return text.replace("$", "\\$") if text else text


SEGMENT_LABELS = {
    "A": "Young Growth",
    "B": "Steady Saver",
    "C": "Passive Holder",
    "D": "High Net Worth",
    "E": "New to Investing",
}

SEGMENT_COLORS = {
    "A": "#3b82f6",
    "B": "#10b981",
    "C": "#f59e0b",
    "D": "#8b5cf6",
    "E": "#ec4899",
}

FRAMING_ICONS: dict[str, str] = {}
INCENTIVE_ICONS: dict[str, str] = {}


def _status_pill(status: str) -> str:
    if status == "approved":
        return '<span class="approved-pill">✓ Approved</span>'
    return '<span class="rejected-pill">✗ Rejected</span>'


def _incentive_display(incentive_type: str, incentive_value: float) -> str:
    if incentive_type == "deposit_match_pct":
        return f"{incentive_value:.1f}% match"
    elif incentive_type == "fee_waiver":
        return f"{incentive_value:.0f}mo fee waiver"
    elif incentive_type == "rate_boost":
        return f"+{incentive_value:.1f}% APY"
    else:
        return f"USD {incentive_value:.0f}"


def _live_card_html(v: dict, index: int) -> str:
    seg = v.get("segment_id", "?")
    seg_label = SEGMENT_LABELS.get(seg, seg)
    framing = v.get("framing", "")
    incentive_type = v.get("incentive_type", "")
    tone = v.get("tone", "")
    cta = v.get("cta_style", "")
    incentive_val = v.get("incentive_value", 0)
    offer_text = _esc(v.get("offer_text", ""))
    rationale = _esc(v.get("offer_rationale", ""))
    status = v.get("status", "approved")
    pill = _status_pill(status)
    rejection = _esc(v.get("rejection_reason") or "")
    ival_display = _incentive_display(incentive_type, incentive_val)

    rejection_html = (
        f'<div style="color:#fca5a5;font-size:12px;margin-top:6px;">{rejection}</div>'
        if rejection else ""
    )
    rationale_html = (
        f'<div style="color:#64748b;font-size:11px;margin-top:6px;font-style:italic;">{rationale}</div>'
        if rationale and status == "approved" else ""
    )
    mode = v.get("selection_mode", "explore")
    mode_badge = {
        "exploit":         '<span style="background:#1e3a5f;color:#60a5fa;padding:1px 6px;border-radius:4px;font-size:10px;font-weight:700;">EXPLOIT</span>',
        "exploit_mutated": '<span style="background:#1e3a5f;color:#93c5fd;padding:1px 6px;border-radius:4px;font-size:10px;font-weight:700;">EXPLOIT~</span>',
        "explore":         '<span style="background:#3b1f1f;color:#fbbf24;padding:1px 6px;border-radius:4px;font-size:10px;font-weight:700;">EXPLORE</span>',
    }.get(mode, "")
    return f"""
<div class="live-variant-card">
  <div style="display:flex;align-items:center;gap:8px;margin-bottom:6px;">
    <span style="font-weight:700;color:#e2e8f0;">#{index} &nbsp; Seg {seg} — {seg_label}</span>
    {pill} {mode_badge}
  </div>
  <div style="font-size:13px;color:#94a3b8;margin-bottom:6px;">
    <b>{framing}</b> &nbsp;·&nbsp;
    <b>{incentive_type}</b> &nbsp;·&nbsp;
    <b>{ival_display}</b> &nbsp;·&nbsp;
    <b>{tone}</b> &nbsp;·&nbsp;
    <b>{cta}</b>
  </div>
  <div class="offer-text">{offer_text}</div>
  {rationale_html}
  {rejection_html}
</div>
"""


def build_variant_df(variants: list[dict], metrics: list[dict]) -> pd.DataFrame:
    metric_map = {m["variant_id"]: m for m in metrics}
    rows = []
    for v in variants:
        m = metric_map.get(v["variant_id"], {})
        itype = v.get("incentive_type", "cash_bonus")
        ival = v.get("incentive_value", 0)
        mode = v.get("selection_mode", "explore")
        rows.append({
            "Seg":            v["segment_id"],
            "Segment":        SEGMENT_LABELS.get(v["segment_id"], ""),
            "Mode":           mode[:7],
            "Framing":        v.get("framing", ""),
            "Incentive Type": itype,
            "Incentive":      _incentive_display(itype, ival),
            "Tone":           v.get("tone", ""),
            "CTA":            v.get("cta_style", ""),
            "CR":             f'{m.get("conversion_rate", 0):.1%}' if m else "—",
            "Avg Deposit":    f'${m.get("avg_deposit", 0):,.0f}' if m else "—",
            "Avg LTV":        f'${m.get("avg_ltv_90", 0):.2f}' if m else "—",
            "Status":         v.get("status", ""),
            "Rejection":      v.get("rejection_reason") or "",
            "_vid":           v["variant_id"],
        })
    return pd.DataFrame(rows)


def ltv_trend_chart(round_data: list[dict]) -> go.Figure:
    rounds = [r["round"] for r in round_data]
    mean_ltvs = [r["summary"].get("mean_avg_ltv_90", 0) for r in round_data]
    exploit_ltvs = [r["summary"].get("exploit_avg_ltv") or r["summary"].get("mean_avg_ltv_90", 0) for r in round_data]
    top30_ltvs = [r["summary"].get("top_30_pct_ltv", 0) for r in round_data]

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=rounds, y=exploit_ltvs, mode="lines+markers",
        name="Exploit LTV (bandit's best picks)",
        line=dict(color="#10b981", width=3), marker=dict(size=10),
    ))
    fig.add_trace(go.Scatter(
        x=rounds, y=top30_ltvs, mode="lines+markers",
        name="Top 30% LTV",
        line=dict(color="#8b5cf6", width=2, dash="dash"), marker=dict(size=8),
    ))
    fig.add_trace(go.Scatter(
        x=rounds, y=mean_ltvs, mode="lines+markers",
        name="Overall Avg LTV (incl. exploration)",
        line=dict(color="#3b82f6", width=2, dash="dot"), marker=dict(size=7),
    ))
    fig.update_layout(
        title="Acquisition LTV Trend — Exploit vs Explore",
        xaxis=dict(title="Round", tickvals=rounds, dtick=1),
        yaxis=dict(title="5yr Acquisition LTV ($)"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        plot_bgcolor="#0f1117", paper_bgcolor="#0f1117",
        font=dict(color="#e2e8f0"), height=400,
    )
    return fig


def conversion_rate_chart(round_data: list[dict]) -> go.Figure:
    records = []
    for rd in round_data:
        m_map = {m["variant_id"]: m for m in rd["metrics"]}
        for v in rd["variants"]:
            if v["status"] != "approved":
                continue
            m = m_map.get(v["variant_id"])
            if m:
                records.append({
                    "Round":   rd["round"],
                    "Segment": SEGMENT_LABELS.get(v["segment_id"], v["segment_id"]),
                    "CR":      m["conversion_rate"],
                })
    if not records:
        return go.Figure()
    df = pd.DataFrame(records)
    df_avg = df.groupby(["Round", "Segment"])["CR"].mean().reset_index()
    fig = px.line(
        df_avg, x="Round", y="CR", color="Segment", markers=True,
        title="Conversion Rate by Segment",
        labels={"CR": "Conv. Rate", "Round": "Round"},
    )
    fig.update_layout(
        plot_bgcolor="#0f1117", paper_bgcolor="#0f1117",
        font=dict(color="#e2e8f0"), height=340,
        yaxis=dict(tickformat=".1%"),
    )
    return fig


def bandit_heatmap(round_data: list[dict]) -> go.Figure:
    if not round_data:
        return go.Figure()
    bandit_state = round_data[-1].get("bandit_state", {})
    rows = []
    for seg, actions in bandit_state.items():
        for a in actions:
            rows.append({
                "Segment": f'{seg} — {SEGMENT_LABELS.get(seg, seg)}',
                "Action":  f'{a["framing"]} / {a["incentive_type"]}',
                "Q-Value": a["q_value"],
            })
    if not rows:
        return go.Figure()
    df = pd.DataFrame(rows)
    pivot = df.pivot_table(index="Segment", columns="Action", values="Q-Value", aggfunc="mean")
    fig = px.imshow(
        pivot,
        title="Bandit Q-Values: Best Trait Combos per Segment (Final Round)",
        color_continuous_scale="Blues",
        labels=dict(color="Q-Value ($)"),
        aspect="auto",
    )
    fig.update_layout(
        plot_bgcolor="#0f1117", paper_bgcolor="#0f1117",
        font=dict(color="#e2e8f0"), height=380,
    )
    return fig


def epsilon_decay_chart(round_data: list[dict]) -> go.Figure:
    n = len(round_data)
    colors = px.colors.sequential.Reds_r[:n] if n <= 9 else ["#ef4444"] * n
    eps_vals = [rd["epsilon"] for rd in round_data]
    fig = go.Figure(go.Bar(
        x=[f"Round {rd['round']}" for rd in round_data],
        y=eps_vals,
        marker_color=colors,
        text=[f"{e:.1%}" for e in eps_vals],
        textposition="outside",
    ))
    fig.update_layout(
        title="Exploration Rate (ε) Decay — Bandit Converging",
        yaxis=dict(title="Epsilon", tickformat=".0%", range=[0, max(eps_vals) * 1.3]),
        plot_bgcolor="#0f1117", paper_bgcolor="#0f1117",
        font=dict(color="#e2e8f0"), height=260,
    )
    return fig


def _build_segment_roi_records(round_data: list[dict]) -> list[dict]:
    """Build per-segment, per-round ROI records from top 30% variants by LTV."""
    records = []
    for rd in round_data:
        m_map = {m["variant_id"]: m for m in rd["metrics"]}
        seg_variants: dict[str, list[dict]] = {}
        for v in rd["variants"]:
            if v["status"] != "approved":
                continue
            m = m_map.get(v["variant_id"])
            if not m:
                continue
            seg = v["segment_id"]
            seg_variants.setdefault(seg, []).append({**v, **m})

        for seg, items in seg_variants.items():
            items.sort(key=lambda x: x["avg_ltv_90"], reverse=True)
            top_n = max(1, math.ceil(len(items) * 0.30))
            top_items = items[:top_n]

            total_rev = sum(
                it["avg_revenue"] * it["conversions"] for it in top_items
            )
            total_cost = sum(
                it["avg_cost"] * it["conversions"] for it in top_items
            )
            total_ltv = sum(it["avg_ltv_90"] for it in top_items) / len(top_items)
            roi = total_rev / total_cost if total_cost > 0 else 0.0

            records.append({
                "Round":   rd["round"],
                "Segment": f"{seg} — {SEGMENT_LABELS.get(seg, seg)}",
                "seg_id":  seg,
                "ROI":     round(roi, 2),
                "Revenue": round(total_rev, 2),
                "Cost":    round(total_cost, 2),
                "Avg LTV": round(total_ltv, 2),
            })
    return records


def roi_by_segment_chart(round_data: list[dict]) -> go.Figure:
    """Revenue / Incentive Cost ratio for top 30% variants, by segment across rounds."""
    records = _build_segment_roi_records(round_data)
    if not records:
        return go.Figure()

    df = pd.DataFrame(records)
    fig = go.Figure()
    for seg_id in sorted(SEGMENT_LABELS.keys()):
        label = f"{seg_id} — {SEGMENT_LABELS[seg_id]}"
        seg_df = df[df["seg_id"] == seg_id].sort_values("Round")
        if seg_df.empty:
            continue
        fig.add_trace(go.Scatter(
            x=seg_df["Round"],
            y=seg_df["ROI"],
            mode="lines+markers+text",
            name=label,
            line=dict(color=SEGMENT_COLORS.get(seg_id, "#888"), width=3),
            marker=dict(size=10),
            text=[f"{r:.1f}x" for r in seg_df["ROI"]],
            textposition="top center",
            textfont=dict(size=11),
        ))

    fig.update_layout(
        title="Revenue / Incentive Cost Ratio — Top 30% Variants by Segment",
        xaxis=dict(title="Round", dtick=1),
        yaxis=dict(title="ROI (Revenue ÷ Cost)", ticksuffix="x"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        plot_bgcolor="#0f1117", paper_bgcolor="#0f1117",
        font=dict(color="#e2e8f0"), height=440,
    )
    fig.add_hline(y=1.0, line_dash="dot", line_color="#475569",
                  annotation_text="Break-even (1.0x)",
                  annotation_position="bottom right",
                  annotation_font_color="#94a3b8")
    return fig


def _top_recommendations(round_data: list[dict], top_k: int = 5) -> pd.DataFrame:
    """Extract the top-k highest-ROI approved variants from the final round."""
    if not round_data:
        return pd.DataFrame()
    final = round_data[-1]
    m_map = {m["variant_id"]: m for m in final["metrics"]}
    rows = []
    for v in final["variants"]:
        if v["status"] != "approved":
            continue
        m = m_map.get(v["variant_id"])
        if not m or m["conversions"] == 0:
            continue
        rev = m["avg_revenue"]
        cost = m["avg_cost"]
        roi = rev / cost if cost > 0 else 0.0
        itype = v.get("incentive_type", "cash_bonus")
        ival = v.get("incentive_value", 0)
        rows.append({
            "Segment":    f'{v["segment_id"]} — {SEGMENT_LABELS.get(v["segment_id"], "")}',
            "seg_id":     v["segment_id"],
            "Framing":    v.get("framing", ""),
            "Incentive":  _incentive_display(itype, ival),
            "Tone":       v.get("tone", ""),
            "CTA":        v.get("cta_style", ""),
            "Conv. Rate": m["conversion_rate"],
            "Avg Deposit": m["avg_deposit"],
            "Avg Revenue": rev,
            "Avg Cost":   cost,
            "ROI":        roi,
            "Net LTV":    m["avg_ltv_90"],
            "offer_text": v.get("offer_text", ""),
            "rationale":  v.get("offer_rationale", ""),
        })
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows).sort_values("ROI", ascending=False).head(top_k)
    df.index = range(1, len(df) + 1)
    return df


def best_per_segment(round_data: list[dict]) -> dict[str, dict]:
    """For each segment, find the single highest-ROI variant from the final round."""
    if not round_data:
        return {}
    final = round_data[-1]
    m_map = {m["variant_id"]: m for m in final["metrics"]}
    best: dict[str, dict] = {}
    for v in final["variants"]:
        if v["status"] != "approved":
            continue
        m = m_map.get(v["variant_id"])
        if not m or m["conversions"] == 0:
            continue
        cost = m["avg_cost"]
        roi = m["avg_revenue"] / cost if cost > 0 else 0.0
        seg = v["segment_id"]
        if seg not in best or roi > best[seg]["roi"]:
            best[seg] = {
                "variant": v,
                "metrics": m,
                "roi": roi,
            }
    return best


# ---------------------------------------------------------------------------
# Run the optimization — live feed
# ---------------------------------------------------------------------------

if run_button:
    st.session_state.round_data = []
    st.session_state.num_rounds_run = num_rounds

    if not os.getenv("OPENAI_API_KEY"):
        st.error("OPENAI_API_KEY not found. Add it to your .env file and restart.")
        st.stop()

    init_db(DB_PATH)

    # ── Live run UI ──────────────────────────────────────────────────────────
    st.subheader("Live Generation Feed")
    status_box = st.empty()
    progress_bar = st.progress(0.0, text="Starting...")

    # Two-column live feed: left = latest promo cards, right = round mini-summary
    feed_left, feed_right = st.columns([3, 1])

    with feed_left:
        st.markdown("##### Variants as they're generated")
        live_feed = st.empty()

    with feed_right:
        st.markdown("##### Round snapshots")
        round_snapshot = st.empty()

    # State for the callback closure
    live_variants: list[dict] = []
    round_snapshots: list[str] = []

    def _status(msg: str) -> None:
        status_box.info(msg)

    def _variant_callback(v: dict) -> None:
        live_variants.append(v)
        # Show most recent 6 variants as HTML cards
        recent = live_variants[-6:]
        cards_html = "".join(
            _live_card_html(v, len(live_variants) - len(recent) + i + 1)
            for i, v in enumerate(recent)
        )
        live_feed.markdown(cards_html, unsafe_allow_html=True)

    try:
        generator = run_optimization(
            constraints=constraints,
            num_rounds=num_rounds,
            variants_per_segment=variants_per_segment,
            fresh_start=True,
            status_callback=_status,
            variant_callback=_variant_callback,
        )

        for round_result in generator:
            rn = round_result["round"]
            total_rn = round_result["num_rounds"]
            st.session_state.round_data.append(round_result)

            progress_bar.progress(
                rn / total_rn,
                text=f"Round {rn}/{total_rn} complete",
            )

            # Update round snapshots panel
            summary = round_result["summary"]
            approved = sum(1 for v in round_result["variants"] if v["status"] == "approved")
            rejected = len(round_result["variants"]) - approved
            round_snapshots.append(
                f"**Round {rn}** — Avg LTV: **\\${summary.get('mean_avg_ltv_90', 0):.2f}**  \n"
                f"{approved} approved &nbsp; {rejected} rejected  \n"
                f"epsilon = {round_result['epsilon']:.1%}"
            )
            round_snapshot.markdown("\n\n---\n\n".join(round_snapshots))
            time.sleep(0.05)

        status_box.success(f"Optimization complete — {num_rounds} rounds finished.")
        progress_bar.progress(1.0, text="Done")

    except Exception as e:
        status_box.error(f"Error: {e}")
        st.exception(e)
        st.stop()

    st.divider()

# ---------------------------------------------------------------------------
# Display results (only when data exists)
# ---------------------------------------------------------------------------

round_data = st.session_state.get("round_data", [])
num_rounds_run = st.session_state.get("num_rounds_run", 4)

if not round_data:
    st.info(
        "Configure constraints and parameters in the sidebar, "
        "then click **Run Optimization** to begin."
    )
    st.stop()

# ---------------------------------------------------------------------------
# Section 1: Optimization Summary — top of page, immediate value
# ---------------------------------------------------------------------------

if len(round_data) >= 2:
    first_ltv    = round_data[0]["summary"].get("mean_avg_ltv_90", 0)
    last_ltv     = round_data[-1]["summary"].get("mean_avg_ltv_90", 0)
    delta        = last_ltv - first_ltv
    pct          = (delta / abs(first_ltv) * 100) if first_ltv != 0 else 0
    first_exploit = round_data[0]["summary"].get("exploit_avg_ltv") or first_ltv
    last_exploit  = round_data[-1]["summary"].get("exploit_avg_ltv") or last_ltv
    exploit_delta = last_exploit - first_exploit
    exploit_pct   = (exploit_delta / abs(first_exploit) * 100) if first_exploit != 0 else 0
    total_variants = sum(len(rd["variants"]) for rd in round_data)
    total_rejected = sum(
        sum(1 for v in rd["variants"] if v["status"] == "rejected")
        for rd in round_data
    )

    sum_cols = st.columns(4)
    sum_cols[0].metric("Variants Evaluated", total_variants)
    sum_cols[1].metric(
        f"Optimized LTV  (R1 → R{len(round_data)})",
        f"${last_exploit:.2f}",
        delta=f"{exploit_pct:+.1f}%  (${exploit_delta:+.2f})",
    )
    sum_cols[2].metric("Rejected by Risk Controls", total_rejected)
    sum_cols[3].metric(
        "Overall Avg LTV (final round)",
        f"${last_ltv:.2f}",
        delta=f"{pct:+.1f}%  (${delta:+.2f})",
    )
    st.caption(
        f"The system evaluated {total_variants} promo variants across {len(round_data)} rounds, "
        f"optimizing the exploit-path acquisition LTV from \\${first_exploit:.2f} to "
        f"\\${last_exploit:.2f} ({exploit_pct:+.1f}%). "
        f"All variants operated within human-defined risk boundaries."
    )

st.divider()

# ---------------------------------------------------------------------------
# Section 2: Recommended Promotions — highest ROI results front and centre
# ---------------------------------------------------------------------------

st.header("Recommended Promotions")
st.markdown(
    "The promotions below returned the most revenue relative to incentive cost "
    "in the final round. These are the campaigns to activate."
)

bps = best_per_segment(round_data)
if bps:
    bp_cols = st.columns(len(bps))
    plan_total_rev  = 0.0
    plan_total_cost = 0.0
    plan_total_conv = 0
    plan_total_shown = 0

    for i, seg_id in enumerate(sorted(bps.keys())):
        entry = bps[seg_id]
        v     = entry["variant"]
        m     = entry["metrics"]
        roi   = entry["roi"]
        itype = v.get("incentive_type", "cash_bonus")
        ival  = v.get("incentive_value", 0)

        seg_total_rev  = m["avg_revenue"] * m["conversions"]
        seg_total_cost = m["avg_cost"] * m["conversions"]
        plan_total_rev  += seg_total_rev
        plan_total_cost += seg_total_cost
        plan_total_conv += m["conversions"]
        plan_total_shown += m["users_shown"]

        with bp_cols[i]:
            st.markdown(f"**Seg {seg_id} — {SEGMENT_LABELS.get(seg_id, '')}**")
            st.metric(
                "ROI",
                f"{roi:.1f}x",
                delta=f"${m['avg_revenue']:.0f} rev / ${m['avg_cost']:.0f} cost",
            )
            st.metric("Net LTV", f"${m['avg_ltv_90']:.2f}")
            st.caption(
                f"**{v.get('framing')}** · "
                f"**{_incentive_display(itype, ival)}** · "
                f"**{v.get('tone')}** · **{v.get('cta_style')}**"
            )
            st.caption(
                f"Conv. rate: {m['conversion_rate']:.1%} · "
                f"Avg deposit: \\${m['avg_deposit']:,.0f}"
            )
            st.caption(
                f"Total rev: \\${seg_total_rev:,.0f} · "
                f"Total cost: \\${seg_total_cost:,.0f} · "
                f"{m['conversions']}/{m['users_shown']} converted"
            )

    plan_net = plan_total_rev - plan_total_cost
    plan_roi = plan_total_rev / plan_total_cost if plan_total_cost > 0 else 0.0

    st.markdown("---")
    st.markdown("##### Full Plan Totals — If These Promos Were Deployed")
    plan_cols = st.columns(5)
    plan_cols[0].metric("Users Reached", f"{plan_total_shown:,}")
    plan_cols[1].metric("Conversions", f"{plan_total_conv:,}")
    plan_cols[2].metric("Total Revenue", f"${plan_total_rev:,.0f}")
    plan_cols[3].metric("Total Incentive Cost", f"${plan_total_cost:,.0f}")
    plan_cols[4].metric("Net Profit", f"${plan_net:,.0f}", delta=f"{plan_roi:.1f}x ROI")

    st.markdown("---")
    st.markdown("##### Top 5 Promotions by ROI — Final Round")
    top_df = _top_recommendations(round_data, top_k=5)
    if not top_df.empty:
        display_cols = [
            "Segment", "Framing", "Incentive", "Tone", "CTA",
            "Conv. Rate", "Avg Revenue", "Avg Cost", "ROI", "Net LTV",
        ]
        styled = (
            top_df[display_cols]
            .style.format({
                "Conv. Rate":  "{:.1%}",
                "Avg Revenue": "${:,.0f}",
                "Avg Cost":    "${:,.0f}",
                "ROI":         "{:.1f}x",
                "Net LTV":     "${:.2f}",
            })
            .background_gradient(subset=["ROI"], cmap="Greens")
            .background_gradient(subset=["Net LTV"], cmap="Blues")
        )
        st.dataframe(styled, use_container_width=True, height=240)

        best_row = top_df.iloc[0]
        st.success(
            f"**Highest-return pick:** {best_row['Segment']} — "
            f"{best_row['Framing']} framing, {best_row['Incentive']} incentive, "
            f"{best_row['Tone']} tone.  "
            f"ROI: {best_row['ROI']:.1f}x  "
            f"(\\${best_row['Avg Revenue']:,.0f} revenue / \\${best_row['Avg Cost']:,.0f} cost)  "
            f"— Net LTV: \\${best_row['Net LTV']:.2f} per user shown."
        )

        for idx, row in top_df.iterrows():
            if row.get("rationale"):
                with st.expander(f"#{idx} — {row['Segment']} — Offer detail"):
                    st.markdown(f"*\"{_esc(row['offer_text'])}\"*")
                    st.caption(_esc(row["rationale"]))

st.divider()

# ---------------------------------------------------------------------------
# Section 3: ROI trend by segment
# ---------------------------------------------------------------------------

st.header("Revenue / Cost Ratio by Segment")
st.caption("Top 30% of variants by LTV, per segment, across rounds.")
st.plotly_chart(roi_by_segment_chart(round_data), use_container_width=True)

st.divider()

# ---------------------------------------------------------------------------
# Section 4: Learning Visualization
# ---------------------------------------------------------------------------

st.header("Learning Curves")

ltv_col, cr_col = st.columns(2)
with ltv_col:
    st.plotly_chart(ltv_trend_chart(round_data), use_container_width=True)
with cr_col:
    st.plotly_chart(conversion_rate_chart(round_data), use_container_width=True)

support_left, support_right = st.columns(2)
with support_left:
    st.plotly_chart(bandit_heatmap(round_data), use_container_width=True)
with support_right:
    st.plotly_chart(epsilon_decay_chart(round_data), use_container_width=True)

st.divider()

# ---------------------------------------------------------------------------
# Section 5: Round-by-Round Results
# ---------------------------------------------------------------------------

st.header("Round-by-Round Results")

for rd in round_data:
    rn           = rd["round"]
    summary      = rd["summary"]
    variants     = rd["variants"]
    metrics      = rd["metrics"]
    epsilon      = rd["epsilon"]
    bandit_state = rd["bandit_state"]

    approved_count = sum(1 for v in variants if v["status"] == "approved")
    rejected_count = len(variants) - approved_count

    prev_ltv  = round_data[rn - 2]["summary"].get("mean_avg_ltv_90") if rn > 1 else None
    curr_ltv  = summary.get("mean_avg_ltv_90", 0)
    ltv_delta = f"  (delta {curr_ltv - prev_ltv:+.2f})" if prev_ltv is not None else ""

    with st.expander(
        f"Round {rn} — Avg LTV \\${curr_ltv:.2f}{ltv_delta} | "
        f"{approved_count} approved, {rejected_count} rejected | "
        f"exploration rate {epsilon:.1%}",
        expanded=(rn == 1),
    ):
        exploit_ltv = summary.get("exploit_avg_ltv")
        top30_ltv   = summary.get("top_30_pct_ltv", 0)

        s_cols = st.columns(6)
        s_cols[0].metric("Overall Avg LTV", f"${curr_ltv:.2f}")
        s_cols[1].metric(
            "Exploit LTV",
            f"${exploit_ltv:.2f}" if exploit_ltv is not None else "—",
        )
        s_cols[2].metric("Top 30% LTV", f"${top30_ltv:.2f}")
        s_cols[3].metric("Conversions", summary.get("total_conversions", 0))
        s_cols[4].metric(
            "Approved",
            f'{approved_count} ({summary.get("exploit_count", 0)} exploit)',
        )
        s_cols[5].metric("Exploration Rate", f"{epsilon:.1%}")

        st.markdown("---")

        df = build_variant_df(variants, metrics)

        def _style_row(row: pd.Series):
            if row["Status"] == "rejected":
                return ["background-color: #1a0a0a; color: #f87171"] * len(row)
            return [""] * len(row)

        display_df = df.drop(columns=["_vid"])
        st.dataframe(
            display_df.style.apply(_style_row, axis=1),
            use_container_width=True,
            height=min(56 + len(display_df) * 38, 600),
        )

        if rn > 1:
            st.markdown("**Bandit top actions learned so far:**")
            ba_cols = st.columns(5)
            for i, (seg, actions) in enumerate(bandit_state.items()):
                with ba_cols[i]:
                    st.markdown(f"**Seg {seg}** — {SEGMENT_LABELS.get(seg, '')}")
                    for a in actions[:2]:
                        st.caption(
                            f"{a['framing']} / {a['incentive_type']}  \n"
                            f"Q = {a['q_value']:.2f}"
                        )

st.divider()

# ---------------------------------------------------------------------------
# Section 6: Variant Deep Dive
# ---------------------------------------------------------------------------

st.header("Variant Deep Dive")

all_variants_flat: list[dict] = []
metric_map_global: dict[str, dict] = {}
for rd in round_data:
    all_variants_flat.extend(rd["variants"])
    for m in rd["metrics"]:
        metric_map_global[m["variant_id"]] = m

dv_col1, dv_col2, dv_col3 = st.columns(3)
filter_round = dv_col1.selectbox(
    "Filter by Round",
    options=["All"] + [str(rd["round"]) for rd in round_data],
)
filter_seg = dv_col2.selectbox(
    "Filter by Segment",
    options=["All"] + [f"{k} — {v}" for k, v in SEGMENT_LABELS.items()],
)
filter_status = dv_col3.selectbox(
    "Filter by Status", options=["All", "Approved", "Rejected"],
)

filtered = all_variants_flat
if filter_round != "All":
    filtered = [v for v in filtered if str(v.get("round")) == filter_round]
seg_key = filter_seg.split(" — ")[0] if " — " in filter_seg else filter_seg
if filter_seg != "All":
    filtered = [v for v in filtered if v.get("segment_id") == seg_key]
if filter_status != "All":
    filtered = [v for v in filtered if v.get("status") == filter_status.lower()]

st.caption(f"Showing {len(filtered)} of {len(all_variants_flat)} variants")

for v in filtered:
    vid       = v["variant_id"]
    m         = metric_map_global.get(vid, {})
    seg_label = SEGMENT_LABELS.get(v.get("segment_id", ""), "")
    status    = v.get("status", "approved")
    ltv_val   = m.get("avg_ltv_90")
    ltv_display = f"\\${ltv_val:.2f}" if ltv_val is not None else "N/A"

    header = (
        f"[R{v.get('round')}] Seg {v.get('segment_id')} — {seg_label} | "
        f"{v.get('framing')} · {v.get('incentive_type')} · {v.get('tone')} | "
        f"LTV: {ltv_display}  {'Approved' if status == 'approved' else 'Rejected'}"
    )

    with st.expander(header, expanded=False):
        card_cols = st.columns([2, 1])
        with card_cols[0]:
            st.markdown("**Offer Text:**")
            st.markdown(
                f'<div class="offer-text">{_esc(v.get("offer_text", ""))}</div>',
                unsafe_allow_html=True,
            )
            if v.get("offer_rationale"):
                st.markdown("**Rationale:**")
                st.caption(_esc(v["offer_rationale"]))
            if status == "rejected":
                st.error(_esc(f"Rejected: {v.get('rejection_reason', 'Unknown reason')}"))

        with card_cols[1]:
            st.markdown("**Variant Traits:**")
            itype = v.get("incentive_type", "cash_bonus")
            ival  = v.get("incentive_value", 0)
            ival_display = _incentive_display(itype, ival)
            for label, val in [
                ("Framing",        v.get("framing")),
                ("Incentive Type", itype),
                ("Incentive",      ival_display),
                ("Tone",           v.get("tone")),
                ("CTA Style",      v.get("cta_style")),
            ]:
                st.markdown(f"- **{label}:** {val}")

        if m:
            st.markdown("**Simulation Outcomes:**")
            out_cols = st.columns(4)
            out_cols[0].metric("Users Shown",  m.get("users_shown", 0))
            out_cols[1].metric("Conversions",  m.get("conversions", 0))
            out_cols[2].metric("Conv. Rate",   f'{m.get("conversion_rate", 0):.1%}')
            out_cols[3].metric("Avg Deposit",  f'${m.get("avg_deposit", 0):,.0f}')
