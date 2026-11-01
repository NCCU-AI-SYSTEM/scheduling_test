"""Planner self-consistency: sample n plans, keep a condition hard only when most samples agree.

A condition seen in fewer than min_agree samples is not thrown away: on the must side it becomes
a soft condition (ConditionResult.should) that adds to the score instead of filtering. This is
aimed at the 10-17% of condition-free queries where one planner run invents a condition
(v4 REPORT 6.4), at the cost of n planner calls (they run in parallel on one Ollama server).
"""

from __future__ import annotations

from collections import Counter

from src.parsers.base import ConditionResult


def _key(dim: str, v):
    """hour_range is an ordered pair; every other list is a set of values."""
    if not isinstance(v, list):
        return v
    return tuple(v) if dim == "hour_range" else tuple(sorted(v))


def vote_conditions(samples: list[ConditionResult], min_agree: int) -> ConditionResult:
    """A failed sample is passed as an empty ConditionResult and votes for nothing."""
    out: dict[str, dict] = {"must": {}, "must_not": {}}
    should: dict = {}
    for side in ("must", "must_not"):
        seen: dict[tuple, object] = {}
        votes: Counter = Counter()
        for s in samples:
            for dim, v in getattr(s, side).items():
                k = (dim, _key(dim, v))
                votes[k] += 1
                seen.setdefault(k, v)
        for (dim, k), n in sorted(votes.items(), key=lambda x: -x[1]):
            if n >= min_agree and dim not in out[side]:
                out[side][dim] = seen[(dim, k)]
            elif side == "must" and dim not in out["must"] and dim not in should:
                should[dim] = seen[(dim, k)]
    should = {d: v for d, v in should.items() if d not in out["must"]}
    return ConditionResult(must=out["must"], must_not=out["must_not"], should=should)
