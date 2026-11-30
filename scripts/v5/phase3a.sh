#!/usr/bin/env bash
# v5 phase 3a: retrieval alone on T2 (hard topic drafts, not yet reviewed). Reference plans, so
# need = the sentence and no conditions; differences come from retrieval only. Judge = qwen3:14b
# on pooled top 10, as for the R-set.
#   cd ~/workspace/code/nccu-course/v5 && nohup bash scripts/v5/phase3a.sh > logs/phase3a.out 2>&1 &
cd "$(dirname "$0")/../.." || exit 1
LOG=logs/phase3a.log
PY=.venv/bin/python
OUTD=results/v5/t2
GOLD=data/v5/tset/t2_draft.jsonl
stamp() { echo "[$(date +%H:%M)] $*" >> "$LOG"; }
run() { stamp "run $1"; $PY -m scripts.v4.run_e2e run --name "$@" --gold $GOLD --out-dir $OUTD --planner reference \
  --merge >> "$LOG" 2>&1 || stamp "FAILED $1"; }
mkdir -p $OUTD
for m in $(ollama ps | tail -n +2 | awk '{print $1}'); do ollama stop "$m"; done

stamp "prod"; $PY -m scripts.v4.run_e2e run --name t2_prod --system prod --gold $GOLD --out-dir $OUTD >> "$LOG" 2>&1 || stamp "FAILED prod"
run t2_bm25 --struct
run t2_dense --struct --encoder e5-large-instruct --no-bm25
run t2_hybrid --struct --encoder e5-large-instruct
run t2_hybrid_rr --struct --encoder e5-large-instruct --reranker qwen3-rerank-0.6b
run t2_hybrid_rr512 --struct --encoder e5-large-instruct --reranker qwen3-rerank-0.6b --rerank-max-len 512
# C1: the planner model reorders the top 30 in one call
run t2_hybrid_lw_e4b --struct --encoder e5-large-instruct --listwise gemma4:e4b
run t2_hybrid_rr_lw_e4b --struct --encoder e5-large-instruct --reranker qwen3-rerank-0.6b --rerank-max-len 512 --listwise gemma4:e4b
ollama stop gemma4:e4b
run t2_hybrid_rr_lw_12b --struct --encoder e5-large-instruct --reranker qwen3-rerank-0.6b --rerank-max-len 512 --listwise gemma4:12b
ollama stop gemma4:12b
# C1 on the R-set, on top of the phase 1 default (e4b open planner, reranker 512)
stamp "rset listwise"
$PY -m scripts.v4.run_e2e run --name v5_e4b_open2_rr512_lw --planner gemma4_e4b.open2.rules_rules_u --struct \
  --encoder e5-large-instruct --reranker qwen3-rerank-0.6b --rerank-max-len 512 --merge --named-fix \
  --listwise gemma4:e4b --out-dir results/v5/e2e >> "$LOG" 2>&1 || stamp "FAILED rset lw"
ollama stop gemma4:e4b

stamp "judge"
$PY -m scripts.v4.run_e2e judge --workers 4 --gold $GOLD --out-dir $OUTD >> "$LOG" 2>&1 || stamp "FAILED judge"
ollama stop qwen3:14b
stamp "score"
$PY -m scripts.v4.run_e2e score --aspects data/v4/aspects/gemma4_12b.jsonl --gold $GOLD --out-dir $OUTD >> "$LOG" 2>&1
$PY -m scripts.v5.significance --per-query $OUTD/per_query.jsonl --pairs scripts/v5/phase3a_pairs.json \
  --out results/v5/significance_t2.md >> "$LOG" 2>&1
stamp "rset judge"
$PY -m scripts.v4.run_e2e judge --workers 4 --out-dir results/v5/e2e >> "$LOG" 2>&1 || stamp "FAILED rset judge"
ollama stop qwen3:14b
$PY -m scripts.v4.run_e2e score --aspects data/v4/aspects/gemma4_12b.jsonl --out-dir results/v5/e2e >> "$LOG" 2>&1
$PY -m scripts.v5.significance --per-query results/v5/e2e/per_query.jsonl --pairs scripts/v5/rset_lw_pairs.json \
  --out results/v5/significance_rset_lw.md >> "$LOG" 2>&1
stamp "PHASE3A DONE"
