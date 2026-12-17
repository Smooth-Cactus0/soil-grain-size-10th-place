#!/bin/bash
# Status of runs and downloads on hades. bash hades_status.sh [tag]
W=/home/alexy/work/soilgsd
for L in $W/runs/${1:-*}.log; do
  echo "== $L"
  grep -E "held-out|done in|ALL DONE|Error|Traceback|error" $L | tail -n 12
  tail -n 1 $L
done
echo "== procs"; pgrep -af "train.py|wget|prep_ext" | cut -c1-150
echo "== ext"; for d in $W/ext/*; do echo "$(du -sh $d | cut -f1) $d $(tail -n 2 $d/fetch.log 2>/dev/null | tr '\n' ' ')"; done
nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader
free -g | sed -n 2p
