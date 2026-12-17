#!/bin/bash
# Copy files from WSL to the Windows drop folder so the laptop can scp them: bash hades_cp.sh <file>...
O=/mnt/c/Users/alexy/wsl/soilgsd/out/misc
mkdir -p $O
for f in "$@"; do cp "$f" $O/ && echo "copied $(basename "$f")"; done
