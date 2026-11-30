"""run_e2e builds its argument parser without a conflict (2026/11/30: the v5 merge declared --rerank-k twice)."""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_help_runs():
    r = subprocess.run([sys.executable, "scripts/v4/run_e2e.py", "--help"], cwd=ROOT,
                       capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr[-400:]   # argparse raises on a flag declared twice
