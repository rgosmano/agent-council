"""Scoring: Brier, log loss, calibration, after-cost P&L, bootstrap CIs by event."""

from __future__ import annotations

import math
import random
from collections import defaultdict

CLIP = 0.01


def brier(p: float, y: int) -> float:
    return (p - y) ** 2


def logloss(p: float, y: int) -> float:
    p = min(1 - CLIP, max(CLIP, p))
    return -math.log(p if y == 1 else 1 - p)


def mean(xs) -> float:
    xs = list(xs)
    return sum(xs) / len(xs) if xs else float("nan")


def score(probs: list[float], ys: list[int]) -> dict:
    return {
        "n": len(ys),
        "brier": mean(brier(p, y) for p, y in zip(probs, ys)),
        "logloss": mean(logloss(p, y) for p, y in zip(probs, ys)),
    }


def calibration(probs: list[float], ys: list[int], bins: int = 10) -> list[dict]:
    buckets: dict[int, list[tuple[float, int]]] = defaultdict(list)
    for p, y in zip(probs, ys):
        buckets[min(bins - 1, int(p * bins))].append((p, y))
    return [
        {"bin": f"{b / bins:.1f}-{(b + 1) / bins:.1f}", "n": len(v), "mean_pred": mean(p for p, _ in v), "freq_yes": mean(y for _, y in v)}
        for b, v in sorted(buckets.items())
    ]


def paired_bootstrap(a: list[float], b: list[float], ys: list[int], groups: list[str], metric=brier, n_boot: int = 2000, seed: int = 7) -> dict:
    """Mean(metric(a) - metric(b)) with a 95% CI, resampling whole events (correlated markets)."""
    by_group: dict[str, list[float]] = defaultdict(list)
    for pa, pb, y, g in zip(a, b, ys, groups):
        by_group[g].append(metric(pa, y) - metric(pb, y))
    keys = list(by_group)
    point = mean(d for k in keys for d in by_group[k])
    rng = random.Random(seed)
    stats = []
    for _ in range(n_boot):
        sample = [d for k in (rng.choice(keys) for _ in keys) for d in by_group[k]]
        stats.append(mean(sample))
    stats.sort()
    return {"diff": point, "lo": stats[int(0.025 * n_boot)], "hi": stats[int(0.975 * n_boot) - 1], "n_events": len(keys)}


def pnl_summary(trades: list[dict], bankroll: float) -> dict:
    """trades: dicts with stake, pnl, resolved_ts. Equity curve in resolution order."""
    if not trades:
        return {"n_trades": 0, "total_pnl": 0.0, "staked": 0.0, "roi_on_stake": float("nan"), "win_rate": float("nan"), "max_drawdown": 0.0, "return_on_bankroll": 0.0}
    equity, peak, mdd = 0.0, 0.0, 0.0
    for t in sorted(trades, key=lambda t: t["resolved_ts"]):
        equity += t["pnl"]
        peak = max(peak, equity)
        mdd = max(mdd, peak - equity)
    staked = sum(t["stake"] for t in trades)
    total = sum(t["pnl"] for t in trades)
    return {
        "n_trades": len(trades),
        "total_pnl": total,
        "staked": staked,
        "roi_on_stake": total / staked if staked else float("nan"),
        "win_rate": mean(1.0 if t["pnl"] > 0 else 0.0 for t in trades),
        "max_drawdown": mdd,
        "return_on_bankroll": total / bankroll,
    }
