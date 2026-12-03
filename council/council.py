"""One market through the council: round 1 seats, then the Contrarian, then the baseline."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

from .aggregate import CouncilVote, aggregate
from .data.types import Snapshot
from .prompts import contrarian_addendum, research_brief
from .seats import Roster, SeatResult


@dataclass
class MarketRun:
    snapshot: Snapshot
    seat_results: list[SeatResult]
    baseline: SeatResult | None
    vote: CouncilVote | None


def run_market(s: Snapshot, roster: Roster, pool: ThreadPoolExecutor) -> MarketRun:
    brief = research_brief(s)
    seed = f"{s.meta.market_id}:{s.decision_ts}"
    first = [seat for seat in roster.seats if not seat.second_round]
    second = [seat for seat in roster.seats if seat.second_round]

    futures = [pool.submit(seat.forecast, brief, seed) for seat in first]
    base_future = pool.submit(roster.baseline.forecast, brief, seed) if roster.baseline else None
    results = [f.result() for f in futures]

    others = [r.output.fair_prob for r in results if r.output]
    if second:
        brief2 = brief + contrarian_addendum(others) if others else brief
        results += [f.result() for f in [pool.submit(seat.forecast, brief2, seed) for seat in second]]

    answered = [(r.output.fair_prob, r.output.confidence, r.output.action) for r in results if r.output]
    return MarketRun(s, results, base_future.result() if base_future else None, aggregate(answered))
