#!/usr/bin/env bash
# v5 phase 3b: follow-ups to 3a. On T2 dense alone beat BM25 + dense (0.814 vs 0.739) and listwise
# helped (+0.079), but on the R-set listwise hurt preferences (-0.167) and named lookups.
#   T2: dense + reranker, dense + reranker + listwise
#   R-set: listwise only without preferences or names (gate); dense without BM25
#   cd ~/workspace/code/nccu-course/v5 && nohup bash scripts/v5/phase3b.sh > logs/phase3b.out 2>&1 &
cd "$(dirname "$0")/../.." || exit 1
LOG=logs/phase3b.log
PY=.venv/bin/python
stamp() { echo "[$(date +%H:%M)] $*" >> "$LOG"; }
RR="--struct --encoder e5-large-instruct --reranker qwen3-rerank-0.6b --rerank-max-len 512 --merge"
t2() { stamp "t2 $1"; $PY -m scripts.v4.run_e2e run --name "$@" $RR --planner reference --gold data/v5/tset/t2_draft.jsonl \
  --out-dir results/v5/t2 >> "$LOG" 2>&1 || stamp "FAILED $1"; }
rs() { stamp "rset $1"; $PY -m scripts.v4.run_e2e run --name "$@" $RR --planner gemma4_e4b.open2.rules_rules_u --named-fix \
  --out-dir results/v5/e2e >> "$LOG" 2>&1 || stamp "FAILED $1"; }
for m in $(ollama ps | tail -n +2 | awk '{print $1}'); do ollama stop "$m"; done

t2 t2_dense_rr512 --no-bm25
t2 t2_dense_rr_lw_e4b --no-bm25 --listwise gemma4:e4b
rs v5_e4b_open2_rr512_lwg --listwise gemma4:e4b --listwise-gate
rs v5_e4b_open2_rr512_dense --no-bm25
rs v5_e4b_open2_rr512_dense_lwg --no-bm25 --listwise gemma4:e4b --listwise-gate
ollama stop gemma4:e4b

for S in t2 e2e; do
  G=""; [ $S = t2 ] && G="--gold data/v5/tset/t2_draft.jsonl"
  stamp "judge $S"
  $PY -m scripts.v4.run_e2e judge --workers 4 $G --out-dir results/v5/$S >> "$LOG" 2>&1 || stamp "FAILED judge $S"
  $PY -m scripts.v4.run_e2e score --aspects data/v4/aspects/gemma4_12b.jsonl $G --out-dir results/v5/$S >> "$LOG" 2>&1
done
ollama stop qwen3:14b
$PY -m scripts.v5.significance --per-query results/v5/t2/per_query.jsonl --pairs scripts/v5/phase3b_t2_pairs.json \
  --out results/v5/significance_t2b.md >> "$LOG" 2>&1
$PY -m scripts.v5.significance --per-query results/v5/e2e/per_query.jsonl --pairs scripts/v5/phase3b_rset_pairs.json \
  --show 6 --out results/v5/significance_rset_3b.md >> "$LOG" 2>&1
stamp "PHASE3B DONE"
