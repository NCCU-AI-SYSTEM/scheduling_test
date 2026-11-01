#!/usr/bin/env bash
# v5 phase 1f: open prompt v3 (11 more examples, fixed prefix 1,148 tokens so Ollama reuses its
# cache past the checkpoint; LAB_NOTEBOOK 07:55). Quality on the R-set and T1b, latency GPU / CPU.
#   cd ~/workspace/code/nccu-course/v5 && nohup bash scripts/v5/phase1f.sh > logs/phase1f.out 2>&1 &
cd "$(dirname "$0")/../.." || exit 1
LOG=logs/phase1f.log
PY=.venv/bin/python
OUTD=results/v5/e2e
COMMON="--struct --encoder e5-large-instruct --reranker qwen3-rerank-0.6b --rerank-max-len 512 --merge --out-dir $OUTD --named-fix"
stamp() { echo "[$(date +%H:%M)] $*" >> "$LOG"; }
run() { stamp "run $1"; $PY -m scripts.v4.run_e2e run --name "$@" $COMMON >> "$LOG" 2>&1 || stamp "FAILED $1"; }
for m in $(ollama ps | tail -n +2 | awk '{print $1}'); do ollama stop "$m"; done

for M in e4b 12b; do
  stamp "plans $M"
  P=data/v4/plans/gemma4_$M
  $PY -m scripts.v5.make_plans open --base gemma4:$M >> "$LOG" 2>&1 && mv $P.open.jsonl $P.open3.jsonl || stamp "FAILED open $M"
  $PY -m scripts.v5.make_plans rules --base gemma4_$M.open3 --policy rules --units >> "$LOG" 2>&1
  $PY -m scripts.v5.eval_t1 gemma4:$M --gold data/v5/tset/t1b_draft.jsonl > logs/eval_t1b_$M.f.out 2>&1 || stamp "FAILED t1b $M"
  $PY -m scripts.v5.eval_t1 gemma4:$M --gold data/v5/tset/t1_draft.jsonl > logs/eval_t1_$M.f.out 2>&1 || stamp "FAILED t1 $M"
done
for m in $(ollama ps | tail -n +2 | awk '{print $1}'); do ollama stop "$m"; done
run v5_e4b_open3_rr512 --planner gemma4_e4b.open3.rules_rules_u
run v5_g12b_open3_rr512 --planner gemma4_12b.open3.rules_rules_u
run v5_g12b_open2_rr512 --planner gemma4_12b.open2.rules_rules_u

stamp "judge"
$PY -m scripts.v4.run_e2e judge --workers 4 --out-dir $OUTD >> "$LOG" 2>&1
ollama stop qwen3:14b
stamp "score"
$PY -m scripts.v4.run_e2e score --aspects data/v4/aspects/gemma4_12b.jsonl --out-dir $OUTD >> "$LOG" 2>&1
$PY -m scripts.v5.significance --per-query $OUTD/per_query.jsonl --pairs scripts/v5/phase1f_pairs.json \
  --show 6 --out results/v5/significance_phase1f.md >> "$LOG" 2>&1
$PY -m scripts.v4.score_planner gemma4_e4b.open2.rules_rules_u gemma4_e4b.open3.rules_rules_u \
  gemma4_12b.open2.rules_rules_u gemma4_12b.open3.rules_rules_u > results/v5/score_planner_open3.txt 2>> "$LOG"

stamp "latency"
$PY -m scripts.v5.latency --planner-only open --planners gemma4:12b gemma4:e4b --cpu-threads 12 4 \
  --cpu-planners gemma4:e4b gemma4:12b --cpu-n 20 >> "$LOG" 2>&1 || stamp "FAILED latency"
mv results/v5/latency_planner_open.json results/v5/latency_planner_open3_idle.json
stamp "PHASE1F DONE"
