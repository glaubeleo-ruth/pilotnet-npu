#!/bin/zsh
# Live view of the Colab experiment run. Ctrl-C stops watching only.
here="${0:A:h}"
while true; do
  out=$(colab exec -s sessions -f "$here/colab_status.py" 2>&1 | grep -v "new version\|colab update\|uv tool\|silence\|^$")
  clear; echo "$out"; echo
  echo "refreshes every 30 s - Ctrl-C to stop watching (the experiments keep running)"
  echo "$out" | grep -q "ALL DONE" && break
  sleep 30
done
