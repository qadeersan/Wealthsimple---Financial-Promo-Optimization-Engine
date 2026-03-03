# FinTech - Promo Optimization Engine

An AI system that autonomously designs, tests, and optimizes financial promotions across customer segments — while keeping humans in control of how much is spent per acquired user.

---

## What It Does

The system runs a loop: generate promo variants, simulate how users respond to them, measure the financial outcome, and feed that signal back into the next round of generation. Each loop the AI learns which offers work best and generates more of them. A human sets a single ceiling — the maximum spend per acquired customer — and the AI operates entirely within it.

---

## How It Works — Step by Step

### Step 1 — Synthesize Users

`promo_engine/user_generator.py`

Because no real customer data is available, the system generates 500 synthetic users — 100 per segment — with realistic statistical distributions drawn from what a fintech would actually know about its customers:

| Segment | Profile | Avg Income | Avg AUM |
|---------|---------|-----------|---------|
| A | Young Growth Investor | $70k | $5k |
| B | Steady Saver | $95k | $35k |
| C | Passive Holder | $55k | $18k |
| D | High Net Worth | $220k | $180k |
| E | New to Investing | $48k | $2k |

Each user has an income, risk score, current AUM, deposit frequency, and engagement score. These drive the simulation later — a Segment D user will deposit far more than a Segment E user when they convert.

---

### Step 2 — Assign Users to Segments

`promo_engine/segmentation.py`

Each user is deterministically assigned to one of the five segments using rule-based logic. The rules are explicit and human-readable — no black-box clustering. Every user has a stable, known segment ID that gets stored with them in the database. This segment ID becomes the *state* that the bandit conditions on.

---

### Step 3 — Human Sets the Spend Ceiling

`promo_engine/constraints.py`

Before a single promo is generated, the human sets one constraint in the dashboard sidebar:

**Max Spend per Acquired User ($)**

This is the only thing the AI cannot override. It represents the maximum dollar cost of an incentive per customer who actually converts. The constraint is type-aware: a 3% deposit match on a $25,000 High Net Worth account costs $750, not $3 — the system calculates this correctly for every incentive type before accepting any variant.

Any variant whose estimated cost exceeds this ceiling is rejected at the gate and never simulated.

---

### Step 4 — Generate Promo Variants (Round 1)

`promo_engine/promo_generator.py`

For each of the 5 segments, the system calls GPT-4o-mini to generate N promo variants (configurable, default 3 per segment). In Round 1, the LLM has no prior data, so it generates freely.

Each variant is a structured JSON object with five trait dimensions:

- **framing** — the emotional angle of the offer: `growth`, `security`, `freedom`, `milestone`, `community`
- **incentive_type** — the type of offer: `cash_bonus`, `fee_waiver`, `deposit_match_pct`, `rate_boost`, `premium_upgrade`, `milestone_bonus`
- **incentive_value** — the specific amount (the LLM chooses this based on cost reasoning)
- **tone** — how the message sounds: `urgent`, `confident`, `educational`, `aspirational`, `friendly`
- **cta_style** — how the call-to-action is framed: `limited_time`, `personalized`, `social_proof`, `milestone_based`, `direct`

The LLM also writes the `offer_text` (the actual promo copy) and an `offer_rationale` explaining its economic reasoning. Each variant gets a unique ID and is stored in the `variants` table.

---

### Step 5 — Gate Every Variant Against the Human Constraint

`promo_engine/constraints.py`

Before anything is simulated, every generated variant is checked against the human spend ceiling. The cost is estimated using segment-average deposit sizes:

- `cash_bonus` → cost = the dollar value directly
- `fee_waiver` → cost = deposit × 0.5% × (months / 12)
- `deposit_match_pct` → cost = deposit × (rate / 100)
- `rate_boost` → cost = deposit × (rate / 100) × (90 / 365)

Variants that exceed the cap are marked `rejected` with a reason. Only approved variants proceed to simulation.

---

### Step 6 — Simulate Financial Outcomes

`promo_engine/simulation.py`

For each approved variant, the simulator runs every user in that variant's segment through a three-stage financial model.

**Stage 1 — Conversion probability**

Each user either converts or doesn't based on a base conversion rate for their segment, modified by the variant's traits. For example:
- `growth` framing on Segment A adds +5% conversion probability
- `deposit_match_pct` incentive adds +4% across the board
- `urgent` tone on Segment A adds +3%

A small amount of noise is added. The result is clamped between 1% and 55%.

**Stage 2 — Deposit amount**

Users who convert make a deposit. The base deposit for the segment is scaled by income relative to the segment average, then multiplied by trait-specific modifiers. `deposit_match_pct` produces the highest deposits (1.45x base) because matched incentives attract larger initial commitments.

**Stage 3 — 90-Day LTV**

For each converted user, the system calculates revenue across 7 streams over the first 90 days:

1. Management fee — 0.5% annual rate, prorated to 90 days on the opening deposit
2. Trading commissions — deposit × trading intensity × 10bps, prorated to 90 days
3. FX / crypto spread — deposit × 15bps, prorated to 90 days
4. Cash account margin — deposit × cash allocation × 1.5% interest spread, prorated to 90 days
5. Premium subscription — uptake probability × $10/month × 3 months
6. Cross-sell revenue — 90-day probability of opening a second product × average value
7. Referral credit — 90-day probability of referring a new user × average referral value

The incentive cost (one-time at acquisition) is then subtracted. The result is the 90-day net LTV for that user–variant pairing, stored in `simulation_results`.

---

### Step 7 — Aggregate Metrics Per Variant

`promo_engine/metrics.py`

After all users have been simulated, results are grouped by `variant_id`. For each variant:

- **Conversion rate** — what fraction of users converted
- **Average deposit** — among converters
- **Average revenue** — 90-day revenue among converters
- **Average cost** — incentive cost among converters
- **Average LTV** — net LTV spread across *all* users shown (including non-converters), because that's what matters for a marketing decision — the expected return per impression

These per-variant metrics feed the bandit and are stored in `variant_metrics`.

---

### Step 8 — Update the Bandit

`promo_engine/bandit.py`

The system uses an **epsilon-greedy contextual multi-armed bandit**. The *state* is the segment ID. The *action* is a specific (framing, incentive_type, tone, cta_style) combination. The *reward* is the variant's average LTV.

After each round, the bandit updates a Q-value table using an incremental average:

```
Q(segment, action) = Q(segment, action) + (reward − Q(segment, action)) / N
```

where N is the number of times that action has been tried for that segment. This is a running average — it converges toward the true expected LTV for each (segment, action) pair as evidence accumulates.

The exploration rate ε starts at 40% and decays by 55% each round:

| Round | Exploration rate |
|-------|-----------------|
| 1 | 40% (fully random — no prior data) |
| 2 | 22% |
| 3 | 12% |
| 4 | 7% |

By Round 4, 93% of selections are exploiting the best-known combinations.

---

### Step 9 — Bandit Prescribes the Next Round

`promo_engine/bandit.py` → `promo_engine/orchestrator.py`

This is the key architectural decision. From Round 2 onward, the bandit does not suggest — it **prescribes**. For each variant slot, the bandit selects the exact (framing, incentive_type, tone, cta_style) tuple and locks it. The LLM's role shrinks to two things only: choosing the `incentive_value` and writing the `offer_text`.

This closes the learning loop cleanly. In earlier architectures, the LLM could drift from the bandit's suggestions. Now the bandit's learning directly controls what gets generated in the next round.

Each prescribed variant is tagged as either:

- **exploit** — the current best-known combination for that segment (Q-value maximising)
- **explore** — a random draw to discover potentially better combinations
- **exploit_mutated** — the best-known combination with one trait randomly swapped, for local search around the optimum

At least one explore slot is guaranteed per segment per round to maintain diversity.

---

### Step 10 — Repeat

The loop runs for N rounds (configurable, default 4). Each iteration:

1. Bandit prescribes trait combos based on accumulated Q-values
2. LLM writes copy and sets incentive values within those combos
3. Constraint gate filters anything over the spend ceiling
4. Simulator scores every approved variant against all segment users
5. Metrics aggregation produces per-variant LTV
6. Bandit updates Q-values and reduces exploration rate

By the final round, the bandit has converged on the highest-LTV trait combinations for each segment. The recommended promotions shown at the top of the dashboard are drawn from this final round.

---

## The Critical Human Decision

The human sets the economic envelope: **how much to spend acquiring a customer**. The AI optimises everything within that boundary but cannot expand it.

This constraint is human for a reason: the AI optimises for long-term LTV, but spend tolerance depends on cash runway, board-mandated CAC targets, and regulatory limits on promotional offers — context the model does not have. Removing this decision from humans would mean an AI system autonomously committing company cash to marketing campaigns without any financial accountability.

---

## Quick Start

```bash
pip install -r requirements.txt
cp .env.example .env
# Add your OpenAI API key to .env
streamlit run app.py
```

## Project Structure

```
promo_engine/
  user_generator.py   # Synthetic user factory (5 segments x 100 users)
  segmentation.py     # Deterministic rule-based segment assignment
  constraints.py      # Human spend ceiling enforcement
  promo_generator.py  # LLM-powered structured promo variant creation
  simulation.py       # 90-day customer LTV financial outcome simulator
  metrics.py          # Per-variant aggregation (LTV, CR, revenue, cost)
  bandit.py           # Epsilon-greedy contextual bandit
  orchestrator.py     # Multi-round optimization loop
  db.py               # Raw SQLite schema and CRUD helpers
app.py                # Streamlit dashboard
```
