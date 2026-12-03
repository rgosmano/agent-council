"""Command line: build-universe, estimate, run, freeze, report, runs.

    python -m council build-universe
    python -m council estimate --split dev
    python -m council run --split dev --mode stub
    python -m council run --split dev --mode live --limit 40 --max-usd 10
    python -m council freeze
    python -m council run --split holdout --mode live --max-usd 60 --confirm-holdout
    python -m council report <run_id>
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

from . import universe
from .config import DATA_DIR, Config
from .council import run_market
from .ledger import Ledger
from .prompts import PROMPT_VERSION, SINGLE_AGENT_BASELINE
from .report import build_report
from .risk import Costs, RiskBook
from .seats import SEAT_MODELS, build_roster

# Rough per-call cost at medium effort (~1.5k input, ~2k output tokens incl. thinking).
EST_PER_CALL = {"claude-opus-5-5": 0.046, "claude-sonnet-5-5": 0.023, "claude-haiku-5-5": 0.0012}


def _split_info() -> dict:
    return json.loads((DATA_DIR / "split.json").read_text(encoding="utf-8"))


def _per_market_estimate() -> float:
    calls = [m for kind, m in SEAT_MODELS.values() if kind == "claude"] + ["claude-opus-5-5"]
    return sum(EST_PER_CALL.get(m, 0.05) for m in calls)


def cmd_estimate(args, cfg: Config) -> None:
    n = len(_split_info()[args.split])
    if args.limit:
        n = min(n, args.limit)
    per = _per_market_estimate()
    print(f"{args.split}: {n} markets x ~${per:.3f} per market = ~${n * per:.2f} Claude API (Codex seat bills to your Codex plan)")


def _check_holdout(args, cfg: Config, ledger: Ledger) -> None:
    if args.mode != "live":
        raise SystemExit("The holdout only runs live. Use the dev split for stub runs.")
    frozen_path = DATA_DIR / "frozen.json"
    if not frozen_path.exists():
        raise SystemExit("Run `python -m council freeze` first: the design must be frozen before the holdout.")
    frozen = json.loads(frozen_path.read_text(encoding="utf-8"))
    if frozen["design_hash"] != cfg.design_hash():
        raise SystemExit(f"Design changed since freeze ({frozen['design_hash']} -> {cfg.design_hash()}). The holdout result would not be honest.")
    if frozen["universe_sha256"] != _split_info()["universe_sha256"]:
        raise SystemExit("Universe changed since freeze.")
    prior = [r for r in ledger.runs() if r["split"] == "holdout" and r["mode"] == "live" and r["run_id"] != args.resume]
    if prior:
        raise SystemExit(f"The holdout was already run ({prior[0]['run_id']}). It runs once. Use --resume only to finish that same run.")
    if not args.confirm_holdout:
        raise SystemExit("Add --confirm-holdout: this is the one-shot holdout run.")


def cmd_run(args, cfg: Config) -> None:
    ledger = Ledger()
    if args.split == "holdout":
        _check_holdout(args, cfg, ledger)
    if args.mode == "live" and not (os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN")):
        raise SystemExit("Live mode needs ANTHROPIC_API_KEY in the environment (never in code or config).")

    items = universe.load_universe(args.split)
    if args.limit:
        items = items[: args.limit]
    info = _split_info()
    run_cfg = cfg["run"]
    roster = build_roster(args.mode, run_cfg["claude_effort"], int(run_cfg["codex_timeout_s"]))
    prompts = {s.key: s.persona.system_prompt() for s in roster.seats}
    prompts[SINGLE_AGENT_BASELINE.key] = SINGLE_AGENT_BASELINE.system_prompt()

    costs = Costs.from_cfg(cfg["costs"])
    book = RiskBook(cfg["risk"], costs)
    if args.resume:
        run_id = args.resume
        if ledger.run(run_id) is None:
            raise SystemExit(f"unknown run {run_id}")
        done = ledger.done_markets(run_id)
        for d in ledger.db.execute("SELECT * FROM decisions WHERE run_id=? AND side IS NOT NULL", (run_id,)):
            day = datetime.fromtimestamp(d["decision_ts"], timezone.utc).strftime("%Y-%m-%d")
            book.day_stake[day] += d["stake"]
            book.cat_day_stake[(day, d["category"])] += d["stake"]
    else:
        run_id = f"{args.split}-{args.mode}-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')}"
        ledger.start_run(run_id, args.split, args.mode, cfg.design_hash(), info["universe_sha256"], PROMPT_VERSION, cfg.raw)
        done = set()

    todo = [(s, r) for s, r in items if s.meta.market_id not in done]
    if args.mode == "live":
        est = len(todo) * _per_market_estimate()
        print(f"run {run_id}: {len(todo)} markets, estimated ~${est:.2f}; budget cap ${args.max_usd:.2f}")
    chunk = int(run_cfg["max_parallel_markets"])
    t0 = time.time()
    status = "done"
    with ThreadPoolExecutor(max_workers=chunk * (len(roster.seats) + 1)) as pool:
        for i in range(0, len(todo), chunk):
            batch = todo[i : i + chunk]
            with ThreadPoolExecutor(max_workers=chunk) as outer:
                runs = list(outer.map(lambda sr: run_market(sr[0], roster, pool), batch))
            for mr in runs:  # risk decisions strictly in decision-time order
                day = datetime.fromtimestamp(mr.snapshot.decision_ts, timezone.utc).strftime("%Y-%m-%d")
                decision = book.decide(mr.snapshot, mr.vote, day)
                ledger.record_market(run_id, mr, decision, prompts, PROMPT_VERSION)
            spent = ledger.spent(run_id)
            print(f"  {min(i + chunk, len(todo))}/{len(todo)} markets  spent ${spent:.2f}  {time.time() - t0:.0f}s", flush=True)
            if args.mode == "live" and spent >= args.max_usd:
                status = "stopped_budget"
                print(f"Budget cap reached. Resume with: python -m council run --split {args.split} --mode live --resume {run_id} --max-usd <new cap>")
                break
    ledger.record_outcomes([r for _, r in items])
    ledger.finish_run(run_id, status)
    out = build_report(run_id, cfg, ledger)
    print(f"run {run_id} {status}. Report: {out}")


def cmd_freeze(args, cfg: Config) -> None:
    info = _split_info()
    frozen = {
        "design_hash": cfg.design_hash(),
        "universe_sha256": info["universe_sha256"],
        "prompt_version": PROMPT_VERSION,
        "seat_models": {k: v[1] or "codex-default" for k, v in SEAT_MODELS.items()},
        "frozen_at": datetime.now(timezone.utc).isoformat(),
    }
    (DATA_DIR / "frozen.json").write_text(json.dumps(frozen, indent=1), encoding="utf-8")
    print(f"Design frozen: {frozen['design_hash']}. Any edit to config.toml, prompts, seats, aggregation or risk code now blocks the holdout run.")


def cmd_runs(args, cfg: Config) -> None:
    ledger = Ledger()
    for r in ledger.runs():
        n = len(ledger.done_markets(r["run_id"]))
        print(f"{r['run_id']}  split={r['split']} mode={r['mode']} markets={n} status={r['status']} design={r['design_hash']} spent=${ledger.spent(r['run_id']):.2f}")


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="council", description="Agent council forecasting backtest (paper only).")
    p.add_argument("--config", default=None)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("build-universe")
    e = sub.add_parser("estimate")
    e.add_argument("--split", choices=["dev", "holdout"], default="dev")
    e.add_argument("--limit", type=int)
    r = sub.add_parser("run")
    r.add_argument("--split", choices=["dev", "holdout"], required=True)
    r.add_argument("--mode", choices=["stub", "live"], required=True)
    r.add_argument("--limit", type=int)
    r.add_argument("--resume")
    r.add_argument("--max-usd", type=float, default=5.0)
    r.add_argument("--confirm-holdout", action="store_true")
    sub.add_parser("freeze")
    rep = sub.add_parser("report")
    rep.add_argument("run_id")
    sub.add_parser("runs")
    args = p.parse_args(argv)
    cfg = Config.load(None if args.config is None else __import__("pathlib").Path(args.config))

    if args.cmd == "build-universe":
        universe.build(cfg)
    elif args.cmd == "estimate":
        cmd_estimate(args, cfg)
    elif args.cmd == "run":
        cmd_run(args, cfg)
    elif args.cmd == "freeze":
        cmd_freeze(args, cfg)
    elif args.cmd == "report":
        print(build_report(args.run_id, cfg))
    elif args.cmd == "runs":
        cmd_runs(args, cfg)


if __name__ == "__main__":
    sys.exit(main())
