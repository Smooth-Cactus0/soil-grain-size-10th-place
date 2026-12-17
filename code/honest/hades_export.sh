#!/bin/bash
# Copy a run's small outputs (predictions, fold map, log) to the Windows drop folder for scp.
TAG=$1
W=/home/alexy/work/soilgsd
O=/mnt/c/Users/alexy/wsl/soilgsd/out/$TAG
mkdir -p $O
cp $W/runs/$TAG/*.npy $W/runs/$TAG/*.json $O/ 2>/dev/null
cp $W/runs/$TAG.log $O/ 2>/dev/null
cp $W/ext/ext_curves.json $O/ 2>/dev/null
ls $O | wc -l
