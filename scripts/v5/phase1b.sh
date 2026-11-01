#!/usr/bin/env bash
# v5 phase 1b: shorter open-field planner prompt (rules own the closed conditions) and the
# 512-token reranker, quality on the R-set and planner latency on GPU and CPU.
#   cd ~/workspace/code/nccu-course/v5 && nohup bash scripts/v5/phase1b.sh > logs/phase1b.out 2>&1 &
cd "$(dirname "$0")/../.." || exit 1
LOG=logs/phase1b.log
PY=.venv/bin/python
OUTD=results/v5/e2e
COMMON="--struct --encoder e5-large-instruct --reranker qwen3-rerank-0.6b --merge --out-dir $OUTD --named-fix"
stamp() { echo "[$(date +%H:%M)] $*" >> "$LOG"; }
run() { stamp "run $1"; $PY -m scripts.v4.run_e2e run --name "$@" $COMMON >> "$LOG" 2>&1 || stamp "FAILED $1"; }

# rules changed at 04:55 (negation binds to the adjacent mention; T1 failures), so the rule
# variants are rebuilt and their R-set runs repeated; t1b is a fresh test split (seed 20261103)
stamp "t1b"
$PY -m scripts.v5.gen_t1 --seed 20261103 --name t1b --workers 4 > logs/gen_t1b.out 2>&1 || stamp "FAILED t1b"
stamp "rules plans"
for M in gemma4:12b gemma4:e4b; do
  $PY -m scripts.v5.make_plans rules --base $M --policy rules --units >> "$LOG" 2>&1
done
stamp "plans open"
$PY -m scripts.v5.make_plans open --base gemma4:e4b >> "$LOG" 2>&1 || stamp "FAILED open e4b"
$PY -m scripts.v5.make_plans open --base gemma4:12b >> "$LOG" 2>&1 || stamp "FAILED open 12b"

stamp "latency"   # both prompts back to back, nothing else on the GPU but Ollama
$PY -m scripts.v5.latency --planner-only v4 --planners gemma4:12b gemma4:e4b --cpu-threads 12 \
  --cpu-planners gemma4:e4b gemma4:12b --cpu-n 20 >> "$LOG" 2>&1 || stamp "FAILED latency v4"
$PY -m scripts.v5.latency --planner-only open --planners gemma4:12b gemma4:e4b --cpu-threads 12 \
  --cpu-planners gemma4:e4b gemma4:12b --cpu-n 20 >> "$LOG" 2>&1 || stamp "FAILED latency open"

ollama stop gemma4:12b; ollama stop gemma4:e4b
run v5_e4b_rulesu --planner gemma4_e4b.rules_rules_u
run v5_g12b_rulesu --planner gemma4_12b.rules_rules_u
run v5_e4b_open --planner gemma4_e4b.open
run v5_g12b_open --planner gemma4_12b.open
run v5_e4b_rulesu_rr512 --planner gemma4_e4b.rules_rules_u --rerank-max-len 512
run v5_e4b_open_rr512 --planner gemma4_e4b.open --rerank-max-len 512

stamp "judge"
$PY -m scripts.v4.run_e2e judge --workers 4 --out-dir $OUTD >> "$LOG" 2>&1
stamp "score"
$PY -m scripts.v4.run_e2e score --aspects data/v4/aspects/gemma4_12b.jsonl --out-dir $OUTD >> "$LOG" 2>&1
$PY -m scripts.v5.significance --per-query $OUTD/per_query.jsonl --pairs scripts/v5/phase1b_pairs.json \
  --show 8 --out results/v5/significance_phase1b.md >> "$LOG" 2>&1
$PY -m scripts.v4.score_planner gemma4_e4b.rules_rules_u gemma4_e4b.open gemma4_12b.rules_rules_u gemma4_12b.open \
  > results/v5/score_planner_open.txt 2>> "$LOG"
stamp "eval t1"
$PY -m scripts.v5.eval_t1 gemma4:e4b gemma4:12b --gold data/v5/tset/t1_draft.jsonl > logs/eval_t1.out 2>&1 || stamp "FAILED eval t1"
$PY -m scripts.v5.eval_t1 gemma4:e4b gemma4:12b --gold data/v5/tset/t1b_draft.jsonl > logs/eval_t1b.out 2>&1 || stamp "FAILED eval t1b"
stamp "PHASE1B DONE"
