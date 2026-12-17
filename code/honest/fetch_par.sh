#!/bin/bash
# Parallel, resumable re-fetch of a Zenodo record already listed by fetch_ext.sh.
# bash fetch_par.sh <name> [nproc]
NAME=$1; NP=${2:-4}
D=/home/alexy/work/soilgsd/ext/$NAME
cd $D || exit 1
pkill -f "$D/fetch_job.sh" 2>/dev/null
for p in $(pgrep -f "wget -q -c"); do
  if [ "$(readlink /proc/$p/cwd)" = "$D" ]; then kill $p; fi
done
sleep 1
cat > fetch_job2.sh <<'EOS'
#!/bin/bash
paste -d' ' - - < urls.txt | sed 's/  out=/ /' | awk '{print $1" "$2}' > pairs.txt
xargs -P NPROC -L 1 bash -c 'wget -q -c -O "out=$1" "$0" || echo "FAILED $1"' < pairs.txt
echo FETCH_DONE
for z in *.zip; do python3 -c "import zipfile,sys; zipfile.ZipFile(sys.argv[1]).extractall('.')" "$z" && echo "unzipped $z"; done
echo ALL_DONE
EOS
sed -i "s/NPROC/$NP/" fetch_job2.sh
setsid nohup bash fetch_job2.sh > fetch.log 2>&1 </dev/null &
disown
sleep 2
echo "parallel fetch started in $D"
