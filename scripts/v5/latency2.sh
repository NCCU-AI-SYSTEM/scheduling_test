#!/usr/bin/env bash
# Planner latency, v4 prompt vs open prompt v2, on an otherwise idle hopelab (05:18 was disturbed).
#   cd ~/workspace/code/nccu-course/v5 && nohup bash scripts/v5/latency2.sh > logs/latency2.out 2>&1 &
cd "$(dirname "$0")/../.." || exit 1
PY=.venv/bin/python
stamp() { echo "[$(date +%H:%M)] $* load=$(cut -d' ' -f1 /proc/loadavg)" >> logs/latency2.log; }
for m in $(ollama ps | tail -n +2 | awk '{print $1}'); do ollama stop "$m"; done
for P in v4 open; do
  stamp "start $P"
  $PY -m scripts.v5.latency --planner-only $P --planners gemma4:12b gemma4:e4b --cpu-threads 12 4 \
    --cpu-planners gemma4:e4b gemma4:12b --cpu-n 20 >> logs/latency2.log 2>&1 || stamp "FAILED $P"
  mv results/v5/latency_planner_$P.json results/v5/latency_planner_${P}_idle.json
done
stamp "LATENCY2 DONE"
