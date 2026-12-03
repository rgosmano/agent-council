"""SQLite ledger: every forecast, vote, price, trade and outcome, per run."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import time
from pathlib import Path

from .config import DATA_DIR

SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
  run_id TEXT PRIMARY KEY, created REAL, split TEXT, mode TEXT, design_hash TEXT,
  universe_sha TEXT, prompt_version TEXT, config_json TEXT, status TEXT, finished REAL
);
CREATE TABLE IF NOT EXISTS forecasts (
  run_id TEXT, market_id TEXT, seat TEXT, model TEXT, prompt_version TEXT, prompt_sha TEXT,
  fair_prob REAL, confidence REAL, action TEXT, output_json TEXT, error TEXT,
  input_tokens INTEGER, output_tokens INTEGER, cost_usd REAL, latency_s REAL, created REAL,
  PRIMARY KEY (run_id, market_id, seat)
);
CREATE TABLE IF NOT EXISTS decisions (
  run_id TEXT, market_id TEXT, venue TEXT, category TEXT, event_id TEXT, title TEXT,
  decision_ts INTEGER, mid REAL, spread REAL, spread_is_estimate INTEGER,
  council_prob REAL, council_conf REAL, n_seats INTEGER, votes_json TEXT,
  side TEXT, contracts INTEGER, entry_price REAL, fee REAL, stake REAL, edge REAL, reason TEXT,
  PRIMARY KEY (run_id, market_id)
);
CREATE TABLE IF NOT EXISTS outcomes (
  market_id TEXT PRIMARY KEY, outcome INTEGER, resolved_ts INTEGER
);
"""


class Ledger:
    def __init__(self, path: Path | None = None):
        self.path = path or DATA_DIR / "ledger.sqlite"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(self.path, check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.executescript(SCHEMA)

    def start_run(self, run_id: str, split: str, mode: str, design_hash: str, universe_sha: str, prompt_version: str, cfg: dict) -> None:
        self.db.execute(
            "INSERT INTO runs VALUES (?,?,?,?,?,?,?,?,?,NULL)",
            (run_id, time.time(), split, mode, design_hash, universe_sha, prompt_version, json.dumps(cfg), "running"),
        )
        self.db.commit()

    def finish_run(self, run_id: str, status: str = "done") -> None:
        self.db.execute("UPDATE runs SET status=?, finished=? WHERE run_id=?", (status, time.time(), run_id))
        self.db.commit()

    def run(self, run_id: str) -> sqlite3.Row | None:
        return self.db.execute("SELECT * FROM runs WHERE run_id=?", (run_id,)).fetchone()

    def runs(self) -> list[sqlite3.Row]:
        return self.db.execute("SELECT * FROM runs ORDER BY created").fetchall()

    def done_markets(self, run_id: str) -> set[str]:
        return {r[0] for r in self.db.execute("SELECT market_id FROM decisions WHERE run_id=?", (run_id,))}

    def spent(self, run_id: str) -> float:
        return self.db.execute("SELECT COALESCE(SUM(cost_usd),0) FROM forecasts WHERE run_id=?", (run_id,)).fetchone()[0]

    def record_market(self, run_id: str, mr, decision, prompts: dict[str, str], prompt_version: str) -> None:
        s = mr.snapshot
        rows = list(mr.seat_results) + ([mr.baseline] if mr.baseline else [])
        for r in rows:
            o = r.output
            self.db.execute(
                "INSERT OR REPLACE INTO forecasts VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    run_id, s.meta.market_id, r.seat, r.model, prompt_version,
                    hashlib.sha256(prompts.get(r.seat, "").encode()).hexdigest()[:16],
                    o.fair_prob if o else None, o.confidence if o else None, o.action if o else None,
                    o.model_dump_json() if o else r.raw[:4000], r.error,
                    r.input_tokens, r.output_tokens, r.cost_usd, r.latency_s, time.time(),
                ),
            )
        v, t = mr.vote, decision.trade
        self.db.execute(
            "INSERT OR REPLACE INTO decisions VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                run_id, s.meta.market_id, s.meta.venue, s.meta.category, s.meta.event_id, s.meta.title,
                s.decision_ts, s.mid, s.spread, int(s.spread_is_estimate),
                v.fair_prob if v else None, v.confidence if v else None, v.n_seats if v else 0,
                json.dumps(v.votes if v else {}),
                t.side if t else None, t.contracts if t else 0, t.price if t else None,
                t.fee if t else 0.0, t.stake if t else 0.0, t.edge if t else None, decision.reason,
            ),
        )
        self.db.commit()

    def record_outcomes(self, resolutions) -> None:
        self.db.executemany(
            "INSERT OR REPLACE INTO outcomes VALUES (?,?,?)",
            [(r.market_id, r.outcome, r.resolved_ts) for r in resolutions],
        )
        self.db.commit()
