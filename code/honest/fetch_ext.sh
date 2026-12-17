#!/bin/bash
# Fetch public external datasets on hades (WSL). bash fetch_ext.sh list|get <zenodo_record_id> <name>
# SandSnap: 7063226 (CC BY 4.0)   Gong & Burningham beach sand-gravel: 21805039 (CC BY 4.0)
MODE=$1; REC=$2; NAME=$3
D=/home/alexy/work/soilgsd/ext/$NAME
mkdir -p $D && cd $D
curl -sL "https://zenodo.org/api/records/$REC" -o record.json
python3 - <<'EOF'
import json
r = json.load(open("record.json"))
print(r.get("metadata", {}).get("title"), "|", r.get("metadata", {}).get("license"))
with open("urls.txt", "w") as f:
    for x in r.get("files", []):
        print(x["key"], round(x["size"] / 1e6, 1), "MB")
        f.write(x["links"]["self"] + "\n  out=" + x["key"] + "\n")
EOF
if [ "$MODE" = "get" ]; then
  cat > fetch_job.sh <<'EOS'
#!/bin/bash
while read -r u; do read -r o; o=${o#  out=}; wget -q -c -O "$o" "$u" || echo "FAILED $o"; done < urls.txt
echo FETCH_DONE
for z in *.zip; do python3 -c "import zipfile,sys; zipfile.ZipFile(sys.argv[1]).extractall('.')" "$z" && echo "unzipped $z"; done
echo ALL_DONE
EOS
  setsid nohup bash fetch_job.sh > fetch.log 2>&1 </dev/null &
  disown
  sleep 2
  echo "download started in $D"
fi
