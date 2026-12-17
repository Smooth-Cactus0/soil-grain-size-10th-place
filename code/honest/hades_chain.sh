#!/bin/bash
# Overnight queue on the training machine: bash hades_chain.sh   (detaches itself; log: runs/chain.log)
#   1. wait for the larger Photogranulometry download (pg_fetch.py --per_state 8), rebuild the external manifest
#   2. wait for cv5 (still on the 3-photo manifest), then train cv6 and cv7 on the larger one
W=/home/alexy/work/soilgsd
DROP=/mnt/c/Users/alexy/wsl/soilgsd
if [ "$1" != "--inner" ]; then
  cp $DROP/hades_chain.sh $DROP/*.py $W/code/
  setsid nohup bash $W/code/hades_chain.sh --inner > $W/runs/chain.log 2>&1 </dev/null &
  disown
  sleep 2
  echo "launched chain"
  exit 0
fi
cd $W
PY=.venv/bin/python
COMMON="--data $W/data --out $W/runs --ext $W/ext --steps 6000 --src_w comp:0.2,pg:0.55,sandsnap:0.25"
until grep -q PG_FETCH_DONE runs/pgfetch8.log || ! pgrep -f pg_fetch.py > /dev/null; do sleep 60; done
echo "fetch finished $(date)"; tail -n 1 runs/pgfetch8.log
$PY code/prep_ext.py --ext $W/ext > runs/prepext3.log 2>&1
echo "manifest rebuilt $(date)"; tail -n 6 runs/prepext3.log
until grep -q "ALL DONE" runs/cv5.log || ! pgrep -f "tag cv5" > /dev/null; do sleep 60; done
echo "cv5 finished $(date)"
$PY code/train.py $COMMON --tag cv6 --seed 3 --arch convnext_small.in12k_ft_in1k > runs/cv6.log 2>&1
echo "cv6 finished $(date)"
$PY code/train.py $COMMON --tag cv7 --seed 5 --arch convnext_tiny.in12k_ft_in1k > runs/cv7.log 2>&1
echo "cv7 finished $(date)"
echo CHAIN_DONE
