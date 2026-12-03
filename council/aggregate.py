"""Vote aggregation: confidence-weighted median, robust to one wild seat."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass


def weighted_median(values: list[float], weights: list[float]) -> float:
    if not values:
        raise ValueError("no values")
    pairs = sorted(zip(values, weights))
    total = sum(w for _, w in pairs)
    acc = 0.0
    for i, (v, w) in enumerate(pairs):
        acc += w
        if acc > total / 2:
            return v
        if acc == total / 2:  # exact tie: average with the next value
            return (v + pairs[i + 1][0]) / 2
    return pairs[-1][0]


@dataclass(frozen=True)
class CouncilVote:
    fair_prob: float
    confidence: float
    n_seats: int
    votes: dict[str, int]  # action -> count

    def majority_supports(self, side: str) -> bool:
        """At least half of the seats that answered asked for this side."""
        action = "buy_yes" if side == "yes" else "buy_no"
        return self.n_seats > 0 and self.votes.get(action, 0) * 2 >= self.n_seats


def aggregate(forecasts: list[tuple[float, float, str]], min_weight: float = 0.05) -> CouncilVote | None:
    """forecasts: (fair_prob, confidence, action) per seat that answered."""
    if not forecasts:
        return None
    probs = [f[0] for f in forecasts]
    weights = [max(min_weight, f[1]) for f in forecasts]
    confs = sorted(f[1] for f in forecasts)
    median_conf = confs[len(confs) // 2] if len(confs) % 2 else (confs[len(confs) // 2 - 1] + confs[len(confs) // 2]) / 2
    return CouncilVote(
        fair_prob=weighted_median(probs, weights),
        confidence=median_conf,
        n_seats=len(forecasts),
        votes=dict(Counter(f[2] for f in forecasts)),
    )
