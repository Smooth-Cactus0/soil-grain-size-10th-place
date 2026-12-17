#!/bin/bash
# One-off: stop the old sequential SandSnap fetcher that raced the parallel one,
# then restart the parallel fetch cleanly for the file both were writing.
D=/home/alexy/work/soilgsd/ext/sandsnap
for p in $(pgrep -f "fetch_job"); do
  if [ "$(readlink /proc/$p/cwd)" = "$D" ]; then kill $p; fi
done
pkill -f "xargs -P" 2>/dev/null
sleep 1
for p in $(pgrep wget); do
  if [ "$(readlink /proc/$p/cwd)" = "$D" ]; then kill $p; fi
done
sleep 1
rm -f "$D/out=2Duck_FRF.zip"
cd $D
setsid nohup bash fetch_job2.sh > fetch.log 2>&1 </dev/null &
disown
sleep 3
pgrep -af wget | cut -c1-60
