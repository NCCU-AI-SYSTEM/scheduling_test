#!/usr/bin/env bash
# v5 phase 1d: phase 1c split by model. e4b first (fits next to the qwen3:14b judge another
# session keeps loaded), 12b once nothing else holds the GPU, then judge, score, significance.
#   cd ~/workspace/code/nccu-course/v5 && nohup bash scripts/v5/phase1d.sh > logs/phase1d.out 2>&1 &
cd "$(dirname "$0")/../.." || exit 1
LOG=logs/phase1d.log
PY=.venv/bin/python
OUTD=results/v5/e2e
COMMON="--struct --encoder e5-large-instruct --reranker qwen3-rerank-0.6b --merge --out-dir $OUTD --named-fix"
stamp() { echo "[$(date +%H:%M)] $*" >> "$LOG"; }
run() { stamp "run $1"; $PY -m scripts.v4.run_e2e run --name "$@" $COMMON >> "$LOG" 2>&1 || stamp "FAILED $1"; }
free_gpu() {   # wait for other sessions' judge runs to end, then unload what they left (keep_alive 30 min)
  while pgrep -f "run_e2e judge" > /dev/null; do sleep 60; done
  for m in $(ollama ps | tail -n +2 | awk '{print $1}'); do ollama stop "$m"; done
}
for f in t1 t1b; do [ -f results/v5/${f}_planner.json ] && mv results/v5/${f}_planner.json results/v5/${f}_planner.oldrules.json; done

stamp "e4b"
P=data/v4/plans/gemma4_e4b
[ -f $P.open.jsonl ] && [ ! -f $P.open2.jsonl ] && mv $P.open.jsonl $P.open2.jsonl   # written 05:58 with the v2 prompt
$PY -m scripts.v5.eval_t1 gemma4:e4b --gold data/v5/tset/t1_draft.jsonl > logs/eval_t1_e4b.out 2>&1 || stamp "FAILED t1 e4b"
$PY -m scripts.v5.eval_t1 gemma4:e4b --gold data/v5/tset/t1b_draft.jsonl > logs/eval_t1b_e4b.out 2>&1 || stamp "FAILED t1b e4b"
ollama stop gemma4:e4b
run v5_e4b_open2 --planner gemma4_e4b.open2
run v5_e4b_open2_rr512 --planner gemma4_e4b.open2 --rerank-max-len 512

stamp "wait for gpu"
free_gpu
stamp "12b"
P=data/v4/plans/gemma4_12b
$PY -m scripts.v5.make_plans open --base gemma4:12b >> "$LOG" 2>&1 && mv $P.open.jsonl $P.open2.jsonl || stamp "FAILED open 12b"
$PY -m scripts.v5.eval_t1 gemma4:12b --gold data/v5/tset/t1_draft.jsonl > logs/eval_t1_12b.out 2>&1 || stamp "FAILED t1 12b"
$PY -m scripts.v5.eval_t1 gemma4:12b --gold data/v5/tset/t1b_draft.jsonl > logs/eval_t1b_12b.out 2>&1 || stamp "FAILED t1b 12b"
ollama stop gemma4:12b
run v5_g12b_open2 --planner gemma4_12b.open2

stamp "judge"
$PY -m scripts.v4.run_e2e judge --workers 4 --out-dir $OUTD >> "$LOG" 2>&1
stamp "score"
$PY -m scripts.v4.run_e2e score --aspects data/v4/aspects/gemma4_12b.jsonl --out-dir $OUTD >> "$LOG" 2>&1
$PY -m scripts.v5.significance --per-query $OUTD/per_query.jsonl --pairs scripts/v5/phase1c_pairs.json \
  --show 8 --out results/v5/significance_phase1c.md >> "$LOG" 2>&1
$PY -m scripts.v4.score_planner gemma4_e4b.rules_rules_u gemma4_e4b.open_v1 gemma4_e4b.open2 \
  gemma4_12b.rules_rules_u gemma4_12b.open_v1 gemma4_12b.open2 > results/v5/score_planner_open2.txt 2>> "$LOG"
stamp "PHASE1D DONE"
