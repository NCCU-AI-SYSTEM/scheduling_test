#!/usr/bin/env bash
# v5 phase 1g: the recommended configuration as a whole. Quality: e4b open prompt v3 + rules,
# dense only, reranker 512 on the R-set and T2. Latency: one query end to end, live, GPU and CPU.
#   cd ~/workspace/code/nccu-course/v5 && nohup bash scripts/v5/phase1g.sh > logs/phase1g.out 2>&1 &
cd "$(dirname "$0")/../.." || exit 1
LOG=logs/phase1g.log
PY=.venv/bin/python
stamp() { echo "[$(date +%H:%M)] $*" >> "$LOG"; }
RR="--struct --encoder e5-large-instruct --reranker qwen3-rerank-0.6b --rerank-max-len 512 --merge --no-bm25"
for m in $(ollama ps | tail -n +2 | awk '{print $1}'); do ollama stop "$m"; done

stamp "rset"
$PY -m scripts.v4.run_e2e run --name v5_e4b_open3_rr512_dense --planner gemma4_e4b.open3.rules_rules_u --named-fix \
  $RR --out-dir results/v5/e2e >> "$LOG" 2>&1 || stamp "FAILED rset"
$PY -m scripts.v4.run_e2e run --name v5_e4b_open3_dense_norerank --planner gemma4_e4b.open3.rules_rules_u --named-fix \
  --struct --encoder e5-large-instruct --merge --no-bm25 --out-dir results/v5/e2e >> "$LOG" 2>&1 || stamp "FAILED rset cpu"
$PY -m scripts.v4.run_e2e judge --workers 4 --out-dir results/v5/e2e >> "$LOG" 2>&1
ollama stop qwen3:14b
$PY -m scripts.v4.run_e2e score --aspects data/v4/aspects/gemma4_12b.jsonl --out-dir results/v5/e2e >> "$LOG" 2>&1
$PY -m scripts.v5.significance --per-query results/v5/e2e/per_query.jsonl --pairs scripts/v5/phase1g_pairs.json \
  --out results/v5/significance_phase1g.md >> "$LOG" 2>&1

stamp "latency"
rm -f results/v5/latency_e2e.jsonl
$PY -m scripts.v5.latency_e2e --mode gpu --n 248 >> "$LOG" 2>&1 || stamp "FAILED gpu"
for T in 12 4; do
  $PY -m scripts.v5.latency_e2e --mode cpu --threads $T --n 40 >> "$LOG" 2>&1 || stamp "FAILED cpu e4b $T"
  $PY -m scripts.v5.latency_e2e --mode cpu --threads $T --n 20 --cpu-planner gemma4:12b >> "$LOG" 2>&1 || stamp "FAILED cpu 12b $T"
done
stamp "PHASE1G DONE"
