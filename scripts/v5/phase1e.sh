#!/usr/bin/env bash
# v5 phase 1e: clean_units now needs 系 / 所 after the name (07:05). Rebuild the unit-cleaned
# variants from cached plans (no planner calls), rerun their R-set systems, rescore T1 / T1b.
#   cd ~/workspace/code/nccu-course/v5 && nohup bash scripts/v5/phase1e.sh > logs/phase1e.out 2>&1 &
cd "$(dirname "$0")/../.." || exit 1
LOG=logs/phase1e.log
PY=.venv/bin/python
OUTD=results/v5/e2e
COMMON="--struct --encoder e5-large-instruct --reranker qwen3-rerank-0.6b --merge --out-dir $OUTD --named-fix"
stamp() { echo "[$(date +%H:%M)] $*" >> "$LOG"; }
run() { stamp "run $1"; $PY -m scripts.v4.run_e2e run --name "$@" $COMMON >> "$LOG" 2>&1 || stamp "FAILED $1"; }

stamp "plans"
for B in gemma4:12b gemma4:e4b gemma4_12b.open2 gemma4_e4b.open2; do
  $PY -m scripts.v5.make_plans rules --base $B --policy rules --units >> "$LOG" 2>&1 || stamp "FAILED rules $B"
done
for M in gemma4:12b gemma4:e4b; do ollama stop $M; done
run v5_e4b_rulesu --planner gemma4_e4b.rules_rules_u
run v5_g12b_rulesu --planner gemma4_12b.rules_rules_u
run v5_e4b_open2 --planner gemma4_e4b.open2.rules_rules_u
run v5_g12b_open2 --planner gemma4_12b.open2.rules_rules_u
run v5_e4b_open2_rr512 --planner gemma4_e4b.open2.rules_rules_u --rerank-max-len 512

stamp "eval t1"
$PY -m scripts.v5.eval_t1 gemma4:e4b gemma4:12b --gold data/v5/tset/t1_draft.jsonl > logs/eval_t1_e.out 2>&1 || stamp "FAILED t1"
$PY -m scripts.v5.eval_t1 gemma4:e4b gemma4:12b --gold data/v5/tset/t1b_draft.jsonl > logs/eval_t1b_e.out 2>&1 || stamp "FAILED t1b"
for M in gemma4:12b gemma4:e4b; do ollama stop $M; done
stamp "judge"
$PY -m scripts.v4.run_e2e judge --workers 4 --out-dir $OUTD >> "$LOG" 2>&1
stamp "score"
$PY -m scripts.v4.run_e2e score --aspects data/v4/aspects/gemma4_12b.jsonl --out-dir $OUTD >> "$LOG" 2>&1
$PY -m scripts.v5.significance --per-query $OUTD/per_query.jsonl --pairs scripts/v5/phase1c_pairs.json \
  --show 8 --out results/v5/significance_phase1e.md >> "$LOG" 2>&1
$PY -m scripts.v4.score_planner gemma4_e4b.rules_rules_u gemma4_e4b.open2.rules_rules_u \
  gemma4_12b.rules_rules_u gemma4_12b.open2.rules_rules_u > results/v5/score_planner_1e.txt 2>> "$LOG"
stamp "PHASE1E DONE"
