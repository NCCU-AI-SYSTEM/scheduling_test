"""Paired significance for R-set comparisons: two systems scored on the same queries.

Per-query differences d = b - a are what both tests resample, so query difficulty cancels
out (Smucker et al., 2007 recommend randomization or bootstrap over the t-test for IR).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

SEED = 20261102


@dataclass(frozen=True)
class BootResult:
    diff: float   # mean(b) - mean(a)
    lo: float
    hi: float
    n: int


def _diffs(a: Sequence[float], b: Sequence[float]) -> np.ndarray:
    if len(a) != len(b):
        raise ValueError(f"paired samples differ in length: {len(a)} vs {len(b)}")
    if not len(a):
        raise ValueError("no paired samples")
    return np.asarray(b, dtype=float) - np.asarray(a, dtype=float)


def paired_bootstrap(a: Sequence[float], b: Sequence[float], n_boot: int = 10000, seed: int = SEED,
                     alpha: float = 0.05) -> BootResult:
    d = _diffs(a, b)
    rng = np.random.default_rng(seed)
    means = d[rng.integers(0, len(d), size=(n_boot, len(d)))].mean(axis=1)
    lo, hi = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    return BootResult(float(d.mean()), float(lo), float(hi), len(d))


def randomization_test(a: Sequence[float], b: Sequence[float], n_perm: int = 10000, seed: int = SEED) -> float:
    """Two-sided sign-flip p value; the smallest reportable value is 1 / (n_perm + 1)."""
    d = _diffs(a, b)
    if not d.any():
        return 1.0
    rng = np.random.default_rng(seed)
    signs = rng.choice((-1.0, 1.0), size=(n_perm, len(d)))
    flipped = np.abs((signs * d).mean(axis=1))
    return float((np.sum(flipped >= abs(d.mean()) - 1e-12) + 1) / (n_perm + 1))


def pair_rows(rows: list[dict], base: str, cand: str, metric: str, group: str) -> tuple[list[str], list[float], list[float]]:
    """Queries both systems have `metric` for, restricted to `group`, sorted by qid."""
    def pick(system: str) -> dict[str, float]:
        return {r["qid"]: float(r[metric]) for r in rows
                if r["system"] == system and group in r["groups"] and metric in r}

    a, b = pick(base), pick(cand)
    qids = sorted(a.keys() & b.keys())
    return qids, [a[q] for q in qids], [b[q] for q in qids]
