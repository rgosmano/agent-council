"""Run report: council vs market vs baselines, calibration, after-cost P&L, seat leaderboard."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

from .aggregate import CouncilVote
from .config import REPORT_DIR, Config
from .ledger import Ledger
from .risk import Costs, RiskBook
from .scoring import brier, calibration, logloss, paired_bootstrap, pnl_summary, score
from .universe import load_universe


def _fmt(x: float, nd: int = 4) -> str:
    return "n/a" if x != x else f"{x:.{nd}f}"


def build_report(run_id: str, cfg: Config, ledger: Ledger | None = None) -> Path:
    ledger = ledger or Ledger()
    run = ledger.run(run_id)
    if run is None:
        raise SystemExit(f"unknown run {run_id}")
    rows = ledger.db.execute(
        """SELECT d.*, o.outcome, o.resolved_ts FROM decisions d JOIN outcomes o USING (market_id)
           WHERE d.run_id=? ORDER BY d.decision_ts""",
        (run_id,),
    ).fetchall()
    fc = ledger.db.execute("SELECT * FROM forecasts WHERE run_id=?", (run_id,)).fetchall()
    by_seat: dict[str, dict[str, object]] = {}
    for f in fc:
        by_seat.setdefault(f["seat"], {})[f["market_id"]] = f

    scored = [r for r in rows if r["council_prob"] is not None]
    ys = [r["outcome"] for r in scored]
    council = [r["council_prob"] for r in scored]
    market = [r["mid"] for r in scored]
    events = [f'{r["venue"]}:{r["event_id"]}' for r in scored]
    always_no = [0.0] * len(scored)

    lines = [f"# Council backtest report: {run_id}", ""]
    warn = []
    if run["mode"] != "live":
        warn.append("**STUB RUN.** Seats are deterministic fakes; these numbers only test the pipeline.")
    if run["split"] != "holdout":
        warn.append("Development split. This is not the holdout result.")
    if len(scored) < 100:
        warn.append(f"Only {len(scored)} scored markets; intervals are wide.")
    est = sum(r["spread_is_estimate"] for r in scored)
    if est:
        warn.append(f"{est} Polymarket markets use an estimated spread ({cfg['polymarket']['spread_estimate']}); their P&L is less certain.")
    ids = {r["market_id"] for r in scored}
    with_ctx = sum(1 for s, _ in load_universe() if s.meta.market_id in ids and s.context)
    warn.append(f"{with_ctx} of {len(scored)} markets carried point-in-time outside data (forecasts, index closes, macro vintages); the rest had prices and rules only.")
    if len(rows) - len(scored):
        warn.append(f"{len(rows) - len(scored)} markets had no valid seat forecasts and are excluded from scoring.")
    lines += [f"> {w}" for w in warn] + [""]

    lines += [
        f"- Split: `{run['split']}`  Mode: `{run['mode']}`  Design hash: `{run['design_hash']}`  Prompt version: `{run['prompt_version']}`",
        f"- Universe: `{run['universe_sha']}`  Markets scored: {len(scored)} across {len(set(events))} events",
        f"- Decision times: {_date(scored[0]['decision_ts']) if scored else '-'} to {_date(scored[-1]['decision_ts']) if scored else '-'}",
        f"- LLM spend this run: ${ledger.spent(run_id):.2f}",
        "",
        "## Forecast accuracy (lower is better)",
        "",
        "| Forecaster | N | Brier | Log loss |",
        "|---|---|---|---|",
    ]
    table = [("Council (weighted median)", council), ("Market price", market), ("Always NO", always_no)]
    base = by_seat.get("single_agent", {})
    sa_rows = [(r, base[r["market_id"]]) for r in scored if r["market_id"] in base and base[r["market_id"]]["fair_prob"] is not None]
    for name, probs in table:
        s = score(probs, ys)
        lines.append(f"| {name} | {s['n']} | {_fmt(s['brier'])} | {_fmt(s['logloss'])} |")
    if sa_rows:
        s = score([f["fair_prob"] for _, f in sa_rows], [r["outcome"] for r, _ in sa_rows])
        lines.append(f"| Single agent (Opus, neutral prompt) | {s['n']} | {_fmt(s['brier'])} | {_fmt(s['logloss'])} |")

    verdict = "n/a"
    if len(scored) >= 2:
        bb = paired_bootstrap(council, market, ys, events, brier)
        bl = paired_bootstrap(council, market, ys, events, logloss)
        if bb["hi"] < 0:
            verdict = "The council **beats** the market price on Brier score (95% CI below zero)."
        elif bb["lo"] > 0:
            verdict = "The council is **worse than** the market price on Brier score (95% CI above zero)."
        else:
            verdict = "The council **does not beat** the market price: the 95% CI on the Brier difference includes zero."
        lines += [
            "",
            "Council minus market, resampling whole events:",
            f"- Brier: {bb['diff']:+.4f} (95% CI {bb['lo']:+.4f} to {bb['hi']:+.4f}, {bb['n_events']} events)",
            f"- Log loss: {bl['diff']:+.4f} (95% CI {bl['lo']:+.4f} to {bl['hi']:+.4f})",
            "",
            f"**Verdict:** {verdict}",
        ]

    # Seat leaderboard, each on the markets it answered
    lines += ["", "## Seat leaderboard", "", "| Seat | Model | Answered | Brier | Market Brier (same markets) | Diff (95% CI) | Errors |", "|---|---|---|---|---|---|---|"]
    row_by_id = {r["market_id"]: r for r in rows}
    for seat, fmap in sorted(by_seat.items()):
        pairs = [(row_by_id[m], f) for m, f in fmap.items() if m in row_by_id and f["fair_prob"] is not None]
        errors = sum(1 for f in fmap.values() if f["error"])
        models = sorted({f["model"] for f in fmap.values()})
        if not pairs:
            lines.append(f"| {seat} | {', '.join(models)} | 0 | - | - | - | {errors} |")
            continue
        sp = [f["fair_prob"] for _, f in pairs]
        mp = [r["mid"] for r, _ in pairs]
        yy = [r["outcome"] for r, _ in pairs]
        gg = [f'{r["venue"]}:{r["event_id"]}' for r, _ in pairs]
        ci = paired_bootstrap(sp, mp, yy, gg, brier) if len(pairs) >= 2 else {"diff": float("nan"), "lo": float("nan"), "hi": float("nan")}
        lines.append(
            f"| {seat} | {', '.join(models)} | {len(pairs)} | {_fmt(score(sp, yy)['brier'])} | {_fmt(score(mp, yy)['brier'])} "
            f"| {ci['diff']:+.4f} ({ci['lo']:+.4f} to {ci['hi']:+.4f}) | {errors} |"
        )
    lines.append("\nA seat whose CI sits above zero is worse than the market; rework or drop it.")

    # P&L after costs
    bankroll = float(cfg["risk"]["bankroll"])
    council_trades = [
        {"stake": r["stake"], "pnl": _pnl(r), "resolved_ts": r["resolved_ts"], "category": r["category"]}
        for r in rows if r["side"]
    ]
    lines += ["", "## Paper P&L after costs", "",
              f"Bankroll ${bankroll:,.0f}, not compounded. Costs: fees, half the spread, and {cfg['costs']['slippage']} slippage on every entry.", "",
              "| Strategy | Trades | Staked | P&L | ROI on stake | Win rate | Max drawdown |", "|---|---|---|---|---|---|---|"]
    strategies = {"Council": council_trades, "Market price (no trades)": []}
    strategies.update(_baseline_strategies(run, rows, by_seat, cfg))
    for name, trades in strategies.items():
        p = pnl_summary(trades, bankroll)
        lines.append(
            f"| {name} | {p['n_trades']} | ${p['staked']:,.0f} | ${p['total_pnl']:+,.0f} | {_fmt(p['roi_on_stake'], 3)} "
            f"| {_fmt(p['win_rate'], 2)} | ${p['max_drawdown']:,.0f} |"
        )

    lines += ["", "## Calibration (council vs market)", "", "| Bin | N council | Pred | Freq YES | N market | Pred | Freq YES |", "|---|---|---|---|---|---|---|"]
    cc, mc = {b["bin"]: b for b in calibration(council, ys)}, {b["bin"]: b for b in calibration(market, ys)}
    for b in sorted(set(cc) | set(mc)):
        c, m = cc.get(b, {}), mc.get(b, {})
        lines.append(
            f"| {b} | {c.get('n', 0)} | {_fmt(c.get('mean_pred', float('nan')), 2)} | {_fmt(c.get('freq_yes', float('nan')), 2)} "
            f"| {m.get('n', 0)} | {_fmt(m.get('mean_pred', float('nan')), 2)} | {_fmt(m.get('freq_yes', float('nan')), 2)} |"
        )

    by_cat: dict[str, list] = {}
    for r in scored:
        by_cat.setdefault(r["category"], []).append(r)
    lines += ["", "## By category", "", "| Category | N | Council Brier | Market Brier |", "|---|---|---|---|"]
    for cat, rs in sorted(by_cat.items()):
        lines.append(
            f"| {cat} | {len(rs)} | {_fmt(score([r['council_prob'] for r in rs], [r['outcome'] for r in rs])['brier'])} "
            f"| {_fmt(score([r['mid'] for r in rs], [r['outcome'] for r in rs])['brier'])} |"
        )

    REPORT_DIR.mkdir(exist_ok=True)
    png = REPORT_DIR / f"{run_id}_calibration.png"
    if _plot(council, market, ys, png):
        lines += ["", f"![calibration]({png.name})"]
    lines += ["", "## Method", "",
              "- Agents saw only a point-in-time snapshot: market rules and prices up to the decision time. No news or web access, so no post-decision information.",
              "- Markets resolve after the seat models' training cutoffs; one market per event (nearest 50% at decision time); dev and holdout split by time with no overlap.",
              "- Council probability is the confidence-weighted median of seat forecasts. Trades need edge above fees + half spread + slippage + threshold, and a seat majority on that side. Sizing is 0.25 Kelly with per-market, per-category and per-day caps, computed in code.",
              "- Intervals resample whole events, because markets within an event are correlated."]
    out = REPORT_DIR / f"{run_id}.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out


def _date(ts: int) -> str:
    return datetime.fromtimestamp(ts, timezone.utc).strftime("%Y-%m-%d")


def _pnl(r) -> float:
    won = (r["outcome"] == 1) == (r["side"] == "yes")
    return (r["contracts"] if won else 0.0) - r["stake"]


def _baseline_strategies(run, rows, by_seat, cfg: Config) -> dict[str, list[dict]]:
    """Always-NO and single-agent traded through the same cost model and risk layer."""
    costs = Costs.from_cfg(cfg["costs"])
    snaps = {s.meta.market_id: (s, r) for s, r in load_universe()}
    always_no, single = [], []
    book_no, book_sa = RiskBook(cfg["risk"], costs), RiskBook(cfg["risk"], costs)
    base = by_seat.get("single_agent", {})
    for row in rows:
        if row["market_id"] not in snaps:
            continue
        s, res = snaps[row["market_id"]]
        day = _date(s.decision_ts)
        # Always NO: a flat max-per-market stake on NO, same costs and daily cap.
        d = _flat_no(book_no, s, day)
        if d:
            always_no.append({"stake": d.stake, "pnl": d.pnl(res.outcome), "resolved_ts": res.resolved_ts})
        f = base.get(row["market_id"])
        if f is not None and f["fair_prob"] is not None:
            vote = CouncilVote(f["fair_prob"], f["confidence"], 1, {f["action"]: 1})
            dec = book_sa.decide(s, vote, day)
            if dec.trade:
                single.append({"stake": dec.trade.stake, "pnl": dec.trade.pnl(res.outcome), "resolved_ts": res.resolved_ts})
    out = {"Always NO (flat stake)": always_no}
    if base:
        out["Single agent (same risk layer)"] = single
    return out


def _flat_no(book: RiskBook, s, day: str):
    from .risk import Trade

    price = book.costs.entry_price(s, "no")
    unit = price + book.costs.per_contract_fee(s.meta.venue, price)
    stake = min(book.bankroll * float(book.r["max_stake_per_market"]),
                book.bankroll * float(book.r["max_stake_per_day"]) - book.day_stake[day])
    n = int(stake // unit)
    if n <= 0:
        return None
    t = Trade("no", n, price, book.costs.fee(s.meta.venue, price, n), 0.0)
    book.day_stake[day] += t.stake
    return t


def _plot(council, market, ys, path: Path) -> bool:
    if not ys:
        return False
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot([0, 1], [0, 1], color="#999999", lw=1, ls="--", label="Perfect calibration")
    for name, probs, color in (("Council", council, "#2a6fdb"), ("Market", market, "#d9822b")):
        bins = calibration(probs, ys)
        ax.plot([b["mean_pred"] for b in bins], [b["freq_yes"] for b in bins], marker="o", color=color, label=name)
    ax.set_xlabel("Forecast probability")
    ax.set_ylabel("Observed YES frequency")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.legend(frameon=False)
    ax.set_title("Calibration")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return True
