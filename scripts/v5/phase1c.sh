#!/usr/bin/env bash
# v5 phase 1c: open planner v2 (named example restored, 05:27) on the R-set and on T1 / T1b.
#   cd ~/workspace/code/nccu-course/v5 && nohup bash scripts/v5/phase1c.sh > logs/phase1c.out 2>&1 &
cd "$(dirname "$0")/../.." || exit 1
LOG=logs/phase1c.log
PY=.venv/bin/python
OUTD=results/v5/e2e
COMMON="--struct --encoder e5-large-instruct --reranker qwen3-rerank-0.6b --merge --out-dir $OUTD --named-fix"
stamp() { echo "[$(date +%H:%M)] $*" >> "$LOG"; }
run() { stamp "run $1"; $PY -m scripts.v4.run_e2e run --name "$@" $COMMON >> "$LOG" 2>&1 || stamp "FAILED $1"; }

stamp "plans open v2"
for M in e4b 12b; do
  P=data/v4/plans/gemma4_$M
  [ -f $P.open.jsonl ] && [ ! -f $P.open_v1.jsonl ] && mv $P.open.jsonl $P.open_v1.jsonl
  $PY -m scripts.v5.make_plans open --base gemma4:$M >> "$LOG" 2>&1 || stamp "FAILED open $M"
  mv $P.open.jsonl $P.open2.jsonl
done
ollama stop gemma4:12b; ollama stop gemma4:e4b
run v5_e4b_open2 --planner gemma4_e4b.open2
run v5_g12b_open2 --planner gemma4_12b.open2
run v5_e4b_open2_rr512 --planner gemma4_e4b.open2 --rerank-max-len 512
stamp "judge"
$PY -m scripts.v4.run_e2e judge --workers 4 --out-dir $OUTD >> "$LOG" 2>&1
stamp "score"
$PY -m scripts.v4.run_e2e score --aspects data/v4/aspects/gemma4_12b.jsonl --out-dir $OUTD >> "$LOG" 2>&1
$PY -m scripts.v5.significance --per-query $OUTD/per_query.jsonl --pairs scripts/v5/phase1c_pairs.json \
  --show 8 --out results/v5/significance_phase1c.md >> "$LOG" 2>&1
$PY -m scripts.v4.score_planner gemma4_e4b.rules_rules_u gemma4_e4b.open_v1 gemma4_e4b.open2 \
  gemma4_12b.rules_rules_u gemma4_12b.open_v1 gemma4_12b.open2 > results/v5/score_planner_open2.txt 2>> "$LOG"
stamp "eval t1"
$PY -m scripts.v5.eval_t1 gemma4:e4b gemma4:12b --gold data/v5/tset/t1_draft.jsonl > logs/eval_t1_v2.out 2>&1 || stamp "FAILED eval t1"
stamp "eval t1b"
$PY -m scripts.v5.eval_t1 gemma4:e4b gemma4:12b --gold data/v5/tset/t1b_draft.jsonl > logs/eval_t1b_v2.out 2>&1 || stamp "FAILED eval t1b"
stamp "PHASE1C DONE"
