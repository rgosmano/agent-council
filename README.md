# Agent council forecasting (backtest MVP)

Five AI "seats" with different lenses, risk rules and model families each forecast a
binary prediction market on Kalshi or Polymarket. A confidence-weighted median turns
their forecasts into one council probability. Deterministic code then decides whether
to paper-trade, and how much. Everything is scored against the market price.

**Paper only. There is no order-placement code in this project.** Live trading stays
a manual step for Renat.

## Seats

| Seat | Lens | Model |
|---|---|---|
| Fed Whisperer | macro and rates, conservative | Claude Opus 5.5 |
| Sharp Money | price path, volume, spread | Claude Sonnet 5.5 |
| Storm Chaser | weather and scheduled-event base rates | Claude Haiku 5.5 |
| Analyst | reference classes only | Claude Opus 5.5 |
| Contrarian | sees the others' numbers, argues against herding | GPT via Codex CLI |
| *Single-agent baseline* | neutral forecaster, not a seat | Claude Opus 5.5 |

Prompts are in `council/prompts.py` and models in `council/seats.py`.

## Honesty guards

- **Point-in-time only.** Agents see a snapshot: market rules plus prices up to the
  decision time (24h before scheduled close). `Snapshot` refuses any price point after
  that time. Agents get no news or web access, because news can't be reliably
  time-filtered. Claude seats have no tools. The Codex seat runs `read-only`, with web
  search disabled, in an empty temporary folder, so it can't read the outcome files.
- **After training cutoff.** The universe starts 2026-07-01. The Claude 5.5 cutoff is
  June 2026.
- **Correlation.** Each event contributes one market: the one closest to 50% at
  decision time. Confidence intervals resample whole events.
- **Costs.** Every P&L number includes the Kalshi taker fee (`0.07·p·(1−p)`, rounded up
  per order), half the spread, and slippage. Polymarket has no historical bid/ask
  data, so its spread is an estimate, and reports flag it.
- **Holdout.** Dev and holdout are split by time, with no overlap. The holdout runs
  live, once, only after `freeze`, and only if nothing in the design changed since.
  "The design" means config, prompts, seats, aggregation and risk code.
- **Sizing in code.** 0.25 Kelly (code refuses more), per-market, per-category-per-day
  and per-day caps, a minimum council confidence, and a seat-majority requirement.
- **Point-in-time outside data.** Each item records when it became public, and
  `Snapshot` rejects anything stamped after the decision time:
  - *Weather:* the latest NWS GFS MOS forecast high for the settlement station, plus the
    previous run. Source: Iowa Environmental Mesonet archive. A run counts only once it
    is 5 hours old (MOS publishes about 4 hours after the model cycle). No key needed.
  - *S&P 500 / Nasdaq-100:* FRED daily closes from before the decision date, plus
    20-day realised volatility.
  - *Macro (CPI, payrolls, GDP, Fed):* ALFRED vintages, meaning the numbers exactly as
    published the day before the decision, plus the Fed target range. Kalshi's macro
    series get these, and so do Polymarket's US Fed and CPI markets.
  - FRED and ALFRED need a free API key in `FRED_API_KEY`. Without it, macro items are
    skipped, and the index markets stay out of the universe because seats couldn't
    see the index level. FRED's website blocks scripted downloads, so the project uses
    the official API rather than working around that.
- **Only what seats can see.** Some markets settle on a live count or price the brief
  never shows: tweet and post counts, ship transits, index and gas levels, market-cap
  rankings, FX rates, "odds" of other markets. These are excluded (`[exclude]` in
  `config.toml`, and the removed Kalshi series). Re-add them once the brief carries
  that data point-in-time.
- **Untrusted text.** Market titles and rules are wrapped in `<market_data>`, and
  every seat is told to treat that text as data.

## Setup

```powershell
$env:UV_PROJECT_ENVIRONMENT = "%USERPROFILE%\.venvs\agent-council"   # short path; this folder is too deep for Windows
uv sync
uv run python -m pytest
```

Live runs need `ANTHROPIC_API_KEY` in the environment (never in code or config), plus
a logged-in Codex CLI. For macro and index data, also set `FRED_API_KEY` (a free key
from your FRED account), then rerun `build-universe`.

## Workflow

```powershell
uv run python -m council build-universe            # fetch + cache resolved markets, write data/split.json
uv run python -m council run --split dev --mode stub   # free pipeline check
uv run python -m council estimate --split dev
uv run python -m council run --split dev --mode live --limit 40 --max-usd 10
# iterate on prompts/config using dev reports only ...
uv run python -m council freeze
uv run python -m council run --split holdout --mode live --max-usd 60 --confirm-holdout
uv run python -m council runs
```

Reports land in `reports/<run_id>.md` with a calibration PNG. Each report includes:
council vs market vs always-NO vs single-agent Brier and log loss, a bootstrap CI on
council-minus-market, a seat leaderboard, after-cost P&L for each strategy,
calibration tables, and a by-category breakdown. Every forecast, vote, price, trade
and outcome is stored in `data/ledger.sqlite`, along with model IDs, the prompt
version and the prompt hash.

## Not built yet

- Forward paper trading on open markets (needs live orderbook polling and a scheduler).
- Point-in-time news research agents (needs a news source with reliable publish
  timestamps).
- Consensus forecasts for macro releases (no free point-in-time source), and outside
  data for Polymarket politics and geopolitics markets.
- The visual "agent office" over the ledger.
