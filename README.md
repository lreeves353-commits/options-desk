# Paper options bot

Defined-risk **call and put debit spreads** on liquid names, sized with fixed risk caps. Options in the backtest are **synthetic** (Black–Scholes on underlying history) so you can run without a paid options data feed.

## Strategy

1. Rank tickers by 20-day momentum (or MIDAS support/resistance).
2. Bullish → buy ~0.55Δ / sell ~0.30Δ **call** spread; bearish → same deltas as a **put** debit spread (~30 DTE).
3. Risk ≤ 5% of equity per trade, ≤ 20% open debit risk.
4. Exit at +50% / −50% of debit paid, or inside 7 DTE.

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
