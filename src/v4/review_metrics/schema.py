"""What the LLM returns for a batch of reviews, validated by pydantic before anything is stored.

Each review is one fixed-order 6-tuple, so a reply costs ~15-20 tokens per review instead of
repeating field names: the endpoint generates a few tokens per second, so output length is
the cost. Types still check every position (a difficulty of -1 or a clarity of 5 is
rejected and sent back for a retry).
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

Polarity = Literal[-2, -1, 0, 1, 2]
Level = Literal[1, 2, 3]

# tuple order; prompt.py describes the same order
ASPECTS = ("clarity", "value", "difficulty", "workload", "assessment", "engagement")
POLARITY_ASPECTS = ("clarity", "value", "assessment", "engagement")
LEVEL_ASPECTS = ("difficulty", "workload")

LABELS = {"clarity": "教學清晰", "value": "課程收穫", "difficulty": "內容難度",
          "workload": "課業負擔", "assessment": "規劃與評量", "engagement": "教學投入"}

Row = tuple[Polarity | None, Polarity | None, Level | None, Level | None, Polarity | None, Polarity | None]


class Batch(BaseModel):
    rows: list[Row] = Field(description="每則評價一列，依評價編號順序;每列 6 個值:"
                                        "[clarity, value, difficulty, workload, assessment, engagement]")


def row_scores(row: Row) -> dict[str, int | None]:
    return dict(zip(ASPECTS, row, strict=True))
