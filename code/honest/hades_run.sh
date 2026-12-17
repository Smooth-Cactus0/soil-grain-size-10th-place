#!/bin/bash
# Detached launcher: bash hades_run.sh <tag> <script.py> [args...]
# Copies the latest code from the Windows drop folder, then runs under nohup.
W=/home/alexy/work/soilgsd
DROP=/mnt/c/Users/alexy/wsl/soilgsd
cp $DROP/*.py $W/code/
TAG=$1; SCRIPT=$2; shift 2
cd $W
setsid nohup .venv/bin/python code/$SCRIPT --data $W/data --out $W/runs --tag $TAG "$@" > $W/runs/$TAG.log 2>&1 </dev/null &
disown
sleep 2   # let setsid take effect before wsl.exe tears the launching session down
echo "launched $TAG"
