"""Where a planner's conditions differ from the gold plan, one dimension at a time.

kind     missing  gold has the dimension on this side, the planner does not
         extra    the planner has it, gold does not
         wrong    both have it on the same side with different values
         flipped  the same value sits on the other side (要 vs 不要); side = gold's side
"""

from __future__ import annotations

from dataclasses import dataclass

from src.parsers.base import ConditionResult

CLOSED_DIMS: tuple[str, ...] = ("weekday", "hour_range", "course_lang", "point", "kind", "lmt_kind")
OPEN_KINDS = frozenset({"必修", "群修"})   # kind values rules do not produce (ROADMAP B1)


@dataclass(frozen=True)
class DimError:
    dim: str
    kind: str
    side: str


def _canon(dim: str, v):
    if dim == "point":
        return float(v[0] if isinstance(v, list) else v)
    if isinstance(v, list):
        return tuple(sorted(v)) if dim != "hour_range" else tuple(v)
    return v


def diff_conditions(gold: ConditionResult, pred: ConditionResult) -> list[DimError]:
    sides = {"must": (gold.must, pred.must), "must_not": (gold.must_not, pred.must_not)}
    other = {"must": "must_not", "must_not": "must"}
    out: list[DimError] = []
    for side, (g, p) in sides.items():
        for dim in sorted(g.keys() | p.keys()):
            gv = _canon(dim, g[dim]) if dim in g else None
            pv = _canon(dim, p[dim]) if dim in p else None
            if gv == pv:
                continue
            if gv is not None and pv is None:
                po = sides[other[side]][1]
                if dim in po and _canon(dim, po[dim]) == gv:
                    out.append(DimError(dim, "flipped", side))
                else:
                    out.append(DimError(dim, "missing", side))
            elif gv is None:
                go = sides[other[side]][0]
                if not (dim in go and _canon(dim, go[dim]) == pv):   # counted as flipped from gold's side
                    out.append(DimError(dim, "extra", side))
            else:
                out.append(DimError(dim, "wrong", side))
    return out


def canonical(c: ConditionResult) -> ConditionResult:
    """Drop kind 通識 next to a 通識 category on the same side: both select the same courses
    (gold writes it both ways, e.g. r046 and r121)."""
    def side(d: dict) -> dict:
        if "lmt_kind" in d and d.get("kind") == ["通識"]:
            return {k: v for k, v in d.items() if k != "kind"}
        return dict(d)

    return ConditionResult(must=side(c.must), must_not=side(c.must_not), should=dict(c.should))


def is_closed(dim: str, gold: ConditionResult, pred: ConditionResult) -> bool:
    """A kind error is open when only 必修 / 群修 are involved."""
    if dim != "kind":
        return dim in CLOSED_DIMS
    vals = {v for c in (gold, pred) for d in (c.must, c.must_not) for v in d.get("kind", [])}
    return not vals or not vals <= OPEN_KINDS
