"""Course review metrics: six aspects per course family, from per-review LLM annotations.

  sources    load past reviews, group by family = (course name, teacher)
  annotate   label each review on six aspects (OpenAI-compatible endpoint, pydantic-ai)
  aggregate  per-family recency-weighted, shrunk mean per aspect; lookup for queries

Preprocessing writes data/v4/review_metrics/; a query only reads the metrics file.
CLI: scripts/v4/review_metrics.py. Design notes: docs/v4/REVIEW_METRICS.md.
"""
