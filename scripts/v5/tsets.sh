#!/usr/bin/env bash
# T1 and T2 drafts, then planners on T1.
#   cd ~/workspace/code/nccu-course/v5 && nohup bash scripts/v5/tsets.sh > logs/tsets.out 2>&1 &
cd "$(dirname "$0")/../.." || exit 1
PY=.venv/bin/python
stamp() { echo "[$(date +%H:%M)] $*" >> logs/tsets.log; }
stamp "gen_t1"; $PY -m scripts.v5.gen_t1 --workers 4 > logs/gen_t1.out 2>&1 || stamp "FAILED gen_t1"
stamp "gen_t2"; $PY -m scripts.v5.gen_t2 > logs/gen_t2.out 2>&1 || stamp "FAILED gen_t2"
stamp "eval_t1"; $PY -m scripts.v5.eval_t1 gemma4:e4b gemma4:12b > logs/eval_t1.out 2>&1 || stamp "FAILED eval_t1"
stamp "TSETS DONE"
