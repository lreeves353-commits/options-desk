# Paper options bot

Defined-risk **call and put debit spreads** on a theme universe (banks, AI-power/nuclear, defense, copper, AI-infra semis), sized with fixed risk caps. Options in the backtest are **synthetic** (Black–Scholes on underlying history) so you can run without a paid options data feed.

## Strategy

Pick a mode in the dashboard dropdown. Every mode still uses defined-risk **call/put debit spreads**:

| Mode | Idea |
|------|------|
| Quant scan | Above 200 + low IVR → call debit; below 200 + high IVR → put debit / call credit |
| IV Rank premium | IVR > 50 → sell defined-risk credit spreads |
| Probability | ~0.20Δ short credits (≈70–85% POP) |
| Bear market | Below 200 MA + neg. momentum + rising IVR |
| Momentum / MIDAS / Trend / Mean rev / Pairs / Vol / Quant mom | Prior directional modes |

Check multiple models in the UI (**All** / multi-select) to run them together as an ensemble — strongest signal per ticker wins. Or pick **Compare all** to simulate every selected strategy separately on the same history and rank returns. Pricing uses Black–Scholes with a realized-vol IV proxy. The dashboard shows IV Rank, delta, theta, POP, expected move, 50/200 MAs, RSI, and fair-value edge.

Risk ≤ 5% of equity per trade, ≤ 20% open risk. Exit at +50% / −50% of premium, or inside 7 DTE.

This is an educational paper system, not a path to 100× returns.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Commands

```bash
# Full backtest (writes output/)
python run.py backtest

# Always-on web monitor (http://127.0.0.1:8090)
python run.py serve

# One paper cycle (state in data/paper_state.json)
python run.py paper

# Inspect today's synthetic spread
python run.py preview NVDA
```

## Always-on deploy (Docker)

```bash
docker compose up -d --build
# Dashboard: http://127.0.0.1:8090
# Logs:      docker compose logs -f
```

## Free cloud host (Render)

**Best no-card free option:** [Render](https://render.com) Free web service.

| Pros | Cons |
|------|------|
| Free, no credit card | Sleeps after ~15 min idle |
| Public HTTPS URL | Local `data/` resets on sleep/restart |
| Docker + `render.yaml` ready | Background loop pauses while asleep |

**Keep it awake + trading:** after deploy, create two free jobs at [cron-job.org](https://cron-job.org):
1. Every 10 minutes → `GET https://YOUR-APP.onrender.com/api/health` (prevents sleep)
2. Every hour → `POST https://YOUR-APP.onrender.com/api/cycle` (paper trade)

**Always-on free (card required):** [Northflank Sandbox](https://northflank.com/pricing) (~$20/mo free credit, no sleep).

Tune parameters in `config.yaml` (`paper.poll_seconds` controls how often the live loop trades).
