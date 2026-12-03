"""Builds the backtest universe: point-in-time snapshots plus outcomes, split by time.

Output files (in data/):
  universe.jsonl  one line per market: {"snapshot": ..., "resolution": ...}
  split.json      dev/holdout membership, the split timestamp, and a content hash
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
from pathlib import Path

from .config import CACHE_DIR, DATA_DIR, Config
from .data.http import CachedHttp
from .data.kalshi import Kalshi
from .data.polymarket import Polymarket
from .data.context import INDEX_SERIES, ContextBuilder, fred_key
from .data.types import ContextItem, MarketMeta, PricePoint, Resolution, Snapshot


def snapshot_to_dict(s: Snapshot) -> dict:
    return asdict(s)


def snapshot_from_dict(d: dict) -> Snapshot:
    return Snapshot(
        meta=MarketMeta(**d["meta"]),
        decision_ts=d["decision_ts"],
        mid=d["mid"],
        spread=d["spread"],
        spread_is_estimate=d["spread_is_estimate"],
        history=tuple(PricePoint(**p) for p in d["history"]),
        context=tuple(ContextItem(**c) for c in d.get("context", [])),
    )


def load_universe(split: str | None = None, path: Path | None = None) -> list[tuple[Snapshot, Resolution]]:
    path = path or DATA_DIR / "universe.jsonl"
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    items = [(snapshot_from_dict(r["snapshot"]), Resolution(**r["resolution"])) for r in rows]
    if split:
        members = set(json.loads((path.parent / "split.json").read_text(encoding="utf-8"))[split])
        items = [it for it in items if it[0].meta.market_id in members]
    return sorted(items, key=lambda it: it[0].decision_ts)


def apply_exclusions(items: list[tuple[MarketMeta, Resolution]], patterns: list[str], exempt_series: frozenset[str] = frozenset()):
    """Drop markets whose deciding quantity (a running count or live price) isn't in the brief.

    Series in `exempt_series` get that quantity from the context builder, so they stay.
    """
    rx = [re.compile(p, re.I) for p in patterns]
    kept, dropped = [], []
    for meta, res in items:
        hidden = meta.series not in exempt_series and any(r.search(meta.title) for r in rx)
        (dropped if hidden else kept).append((meta, res))
    return kept, [m for m, _ in dropped]


def build(cfg: Config, log=print) -> Path:
    u = cfg["universe"]
    start, end = cfg.ts("universe", "start"), cfg.ts("universe", "end")
    horizon = int(u["decision_horizon_hours"]) * 3600
    http = CachedHttp(CACHE_DIR / "http")
    kalshi = Kalshi(http)
    poly = Polymarket(http, spread_estimate=float(cfg["polymarket"]["spread_estimate"]))

    candidates: list[tuple[MarketMeta, Resolution]] = []
    series_list = list(cfg["kalshi"]["series"])
    if not fred_key():
        skipped = [s for s in series_list if s in INDEX_SERIES]
        series_list = [s for s in series_list if s not in INDEX_SERIES]
        log(f"FRED_API_KEY not set: index and macro data skipped; {skipped} left out because seats couldn't see the index level")
    for series in series_list:
        try:
            found = kalshi.list_resolved(series, start, end)
        except Exception as exc:  # unknown series ticker, API change
            log(f"kalshi {series}: skipped ({exc.__class__.__name__}: {exc})")
            continue
        log(f"kalshi {series}: {len(found)} resolved markets")
        candidates += found
    for tag in cfg["polymarket"]["tags"]:
        found = poly.list_resolved(tag, start, end, float(cfg["polymarket"]["min_volume"]), log=log)
        log(f"polymarket {tag}: {len(found)} resolved markets")
        candidates += found

    # one market can carry several Polymarket tags
    seen, unique = set(), []
    for meta, res in candidates:
        if meta.market_id not in seen:
            seen.add(meta.market_id)
            unique.append((meta, res))

    unique, excluded = apply_exclusions(
        unique, cfg.raw.get("exclude", {}).get("title_patterns", []), frozenset(INDEX_SERIES)
    )
    if excluded:
        log(f"excluded {len(excluded)} markets the seats can't see (live counts or prices), e.g. {excluded[0].title[:70]!r}")

    by_event: dict[tuple[str, str], list] = defaultdict(list)
    for meta, res in unique:
        by_event[(meta.venue, meta.event_id)].append((meta, res))

    # Cap events per series in crowded categories (daily weather, election races) so
    # they don't swamp the universe. Sampling by a hash of the event id is
    # deterministic and independent of outcomes.
    caps = {k: int(v) for k, v in u.get("events_per_series_cap", {}).items()}
    per_series: dict[str, list] = defaultdict(list)
    for key, items in by_event.items():
        per_series[items[0][0].series].append(key)
    keep = set()
    for series, keys in per_series.items():
        cap = caps.get(by_event[keys[0]][0][0].category)
        if cap is None:
            keep.update(keys)
            continue
        keys.sort(key=lambda k: hashlib.sha256(f"{k[0]}:{k[1]}".encode()).hexdigest())
        keep.update(keys[:cap])
        if len(keys) > cap:
            log(f"{series}: sampled {cap} of {len(keys)} events")
    by_event = {k: v for k, v in by_event.items() if k in keep}

    def snap(item):
        meta, res = item
        decision = meta.scheduled_close_ts - horizon
        try:
            if meta.venue == "kalshi":
                s = kalshi.snapshot(meta, decision, int(u["lookback_hours"]))
            else:
                s = poly.snapshot(meta, decision, res.resolved_ts, int(u["lookback_hours"]))
        except Exception:
            return None
        if s is None or not (u["min_mid"] <= s.mid <= u["max_mid"]):
            return None
        return s, res

    chosen: list[tuple[Snapshot, Resolution]] = []
    with ThreadPoolExecutor(max_workers=8) as pool:
        for i, ((venue, event), items) in enumerate(sorted(by_event.items())):
            items = items[: int(u["max_candidates_per_event"])]
            snaps = [s for s in pool.map(snap, items) if s]
            # Selection uses only decision-time data: nearest to 50% at decision.
            snaps.sort(key=lambda sr: abs(sr[0].mid - 0.5))
            chosen += snaps[: int(u["max_markets_per_event"])]
            if i % 25 == 0:
                log(f"  events processed {i + 1}/{len(by_event)}, kept {len(chosen)}")

    # Attach point-in-time outside data (forecasts, index levels, macro vintages).
    ctx = ContextBuilder(http)

    def with_context(sr):
        s, r = sr
        try:
            return replace(s, context=ctx.for_snapshot(s)), r
        except Exception as exc:
            log(f"context failed for {s.meta.market_id}: {exc.__class__.__name__}: {exc}")
            return s, r

    with ThreadPoolExecutor(max_workers=6) as pool:
        chosen = list(pool.map(with_context, chosen))
    n_ctx = sum(1 for s, _ in chosen if s.context)
    log(f"context attached to {n_ctx}/{len(chosen)} markets")

    # Split by decision time (resolution can lag the scheduled close by weeks on
    # Polymarket). Holdout = the last fraction of decisions. Dev markets must also
    # resolve before the holdout's first decision, so dev never overlaps it in time.
    chosen.sort(key=lambda sr: sr[0].decision_ts)
    n_hold = max(1, round(len(chosen) * float(u["holdout_fraction"]))) if chosen else 0
    dev, hold = chosen[: len(chosen) - n_hold], chosen[len(chosen) - n_hold :]
    if hold:
        split_ts = hold[0][0].decision_ts
        dropped = [sr for sr in dev if sr[1].resolved_ts >= split_ts]
        dev = [sr for sr in dev if sr[1].resolved_ts < split_ts]
        if dropped:
            log(f"dropped {len(dropped)} dev markets that resolved after the holdout began")

    DATA_DIR.mkdir(exist_ok=True)
    path = DATA_DIR / "universe.jsonl"
    lines = [json.dumps({"snapshot": snapshot_to_dict(s), "resolution": asdict(r)}) for s, r in dev + hold]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    split = {
        "dev": [s.meta.market_id for s, _ in dev],
        "holdout": [s.meta.market_id for s, _ in hold],
        "holdout_starts": min((s.decision_ts for s, _ in hold), default=None),
        "universe_sha256": hashlib.sha256(path.read_bytes()).hexdigest()[:16],
    }
    (DATA_DIR / "split.json").write_text(json.dumps(split, indent=1), encoding="utf-8")
    log(f"universe: {len(dev)} dev + {len(hold)} holdout markets -> {path}")
    return path
