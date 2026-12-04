#!/bin/bash
# Run a queue of experiments sequentially. Each line of the queue file:
#   <run_name> <seed> [key=value ...]
# Logs go to results/runs/<run_name>/log.txt; finished runs (summary.json exists) are skipped.
cd "$(dirname "$0")/.."
while read -r name seed rest; do
  [[ -z "$name" || "$name" == \#* ]] && continue
  [[ -f "results/runs/$name/summary.json" ]] && { echo "skip $name"; continue; }
  mkdir -p "results/runs/$name"
  echo "=== $name seed=$seed $rest  ($(date +%T))"
  .venv/bin/python -W ignore scripts/train.py --name "$name" --seed "$seed" --set $rest > "results/runs/$name/log.txt" 2>&1
  tail -n 16 "results/runs/$name/log.txt" | grep -E "best_ema_tta0|last5_mean_ema|Error" | tr '\n' ' '; echo
done < "$1"
