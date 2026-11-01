"""Named lookups run beside the filtered search instead of inside it.

v4 e4b lost MRR to its own condition filter (0.830 with, 0.886 without): the planner added a
wrong condition to a named query and the named course was filtered out (v4 REPORT 6.4). The
fix there skipped conditions for named courses only; named teachers still went through the
filter. Here the unfiltered run supplies the named targets and the filtered run the rest.
"""

from __future__ import annotations

from collections.abc import Callable


def fuse_named(unfiltered: list, filtered: list, is_target: Callable[[str], bool], k: int) -> list:
    """Targets from the unfiltered run first (their order kept), then the filtered run; no
    duplicates. Hits are src.v4.pipeline.Hit (anything with .course_id)."""
    targets = [h for h in unfiltered if is_target(h.course_id)]
    if not targets:
        return filtered[:k]
    out, seen = [], set()
    for h in targets + filtered:
        if h.course_id not in seen:
            seen.add(h.course_id)
            out.append(h)
    return out[:k]
