#!/usr/bin/env bash
# v5 phase 1: planner variants (rules, unit cleaning, sampling vote, named dual path) and
# reranker budget, end to end on the R-set, then judge new pairs, score, significance.
#   cd ~/workspace/code/nccu-course/v5 && nohup bash scripts/v5/phase1.sh > logs/phase1.out 2>&1 &
cd "$(dirname "$0")/../.." || exit 1
LOG=logs/phase1.log
PY=.venv/bin/python
OUTD=results/v5/e2e
COMMON="--struct --encoder e5-large-instruct --reranker qwen3-rerank-0.6b --merge --out-dir $OUTD"
stamp() { echo "[$(date +%H:%M)] $*" >> "$LOG"; }
run() { stamp "run $1"; $PY -m scripts.v4.run_e2e run --name "$@" $COMMON >> "$LOG" 2>&1 || stamp "FAILED $1"; }
mkdir -p logs $OUTD

for M in gemma4:12b gemma4:e4b; do
  [ -n "$SKIP_PLANS" ] && break
  stamp "plans $M"
  $PY -m scripts.v5.make_plans rules --base $M --policy rules >> "$LOG" 2>&1
  $PY -m scripts.v5.make_plans rules --base $M --policy fill >> "$LOG" 2>&1
  $PY -m scripts.v5.make_plans rules --base $M --policy fill --units >> "$LOG" 2>&1
  $PY -m scripts.v5.make_plans rules --base $M --policy rules --units >> "$LOG" 2>&1
  $PY -m scripts.v5.make_plans sample --base $M --n 3 --temperature 0.7 >> "$LOG" 2>&1
  $PY -m scripts.v5.make_plans vote --base $M --n 3 --min-agree 2 >> "$LOG" 2>&1
  $PY -m scripts.v5.make_plans vote --base $M --n 3 --min-agree 2 --policy rules --units >> "$LOG" 2>&1
done

# planners stay resident for 30 min after sampling (keep_alive) and leave no room for e5 and the
# reranker: the first attempt (04:07) died with CUDA OOM
ollama stop gemma4:12b; ollama stop gemma4:e4b
for T in g12b:gemma4_12b e4b:gemma4_e4b; do
  S=${T%%:*}; P=${T##*:}
  run v5_${S}_base   --planner $P --named-fix
  run v5_${S}_rules  --planner $P.rules_rules --named-fix
  run v5_${S}_fill   --planner $P.rules_fill --named-fix
  run v5_${S}_fillu  --planner $P.rules_fill_u --named-fix
  run v5_${S}_rulesu --planner $P.rules_rules_u --named-fix
  run v5_${S}_vote   --planner $P.vote3 --named-fix --soft-weight 0.2
  run v5_${S}_dual   --planner $P --named-dual
  run v5_${S}_all    --planner $P.rules_rules_u_vote3 --named-dual --soft-weight 0.2
done
run v5_g12b_rr10    --planner gemma4_12b --named-fix --rerank-k 10
run v5_g12b_rr512   --planner gemma4_12b --named-fix --rerank-max-len 512
run v5_g12b_rr10_512 --planner gemma4_12b --named-fix --rerank-k 10 --rerank-max-len 512

stamp "judge"
$PY -m scripts.v4.run_e2e judge --workers 4 --out-dir $OUTD >> "$LOG" 2>&1
stamp "score"
$PY -m scripts.v4.run_e2e score --aspects data/v4/aspects/gemma4_12b.jsonl --out-dir $OUTD >> "$LOG" 2>&1
$PY -m scripts.v5.significance --per-query $OUTD/per_query.jsonl --pairs scripts/v5/phase1_pairs.json \
  --show 8 --out results/v5/significance_phase1.md >> "$LOG" 2>&1
$PY -m scripts.v4.score_planner gemma4:12b gemma4_12b.rules_rules gemma4_12b.rules_fill gemma4_12b.rules_fill_u gemma4_12b.rules_rules_u \
  gemma4_12b.vote3 gemma4_12b.rules_rules_u_vote3 gemma4:e4b gemma4_e4b.rules_rules gemma4_e4b.rules_fill \
  gemma4_e4b.rules_fill_u gemma4_e4b.rules_rules_u gemma4_e4b.vote3 gemma4_e4b.rules_rules_u_vote3 > results/v5/score_planner.txt 2>> "$LOG"
$PY -m scripts.v5.planner_errors gemma4:12b gemma4_12b.rules_rules_u gemma4_12b.rules_rules_u_vote3 \
  gemma4:e4b gemma4_e4b.rules_rules_u gemma4_e4b.rules_rules_u_vote3 >> "$LOG" 2>&1
stamp "PHASE1 DONE"
