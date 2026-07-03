#!/bin/zsh
# Waits for the IKEA ASM RGB zip's Drive download quota to reset (probing a
# 5 MB range every 30 min), then resumes the Phase 4 crop pipeline.
set -u
URL="https://drive.usercontent.google.com/download?id=1CFOH-W-6N50AVA_NqHnm06GUsfpcka0L&export=download&confirm=t"
cd "$(dirname "$0")/.."

while true; do
  code=$(curl -s --max-time 120 -H "Range: bytes=50000000000-50004999999" \
         -o /dev/null -w "%{http_code}" "$URL")
  echo "$(date '+%H:%M') quota probe: HTTP $code"
  if [ "$code" = "206" ]; then
    echo "quota lifted — resuming pipeline"
    PYTHONPATH=src:scripts caffeinate -i .venv/bin/python scripts/run_phase4_rgb.py
    rc=$?
    if [ $rc -eq 0 ]; then
      echo "PIPELINE_COMPLETE"
      exit 0
    fi
    echo "pipeline exited rc=$rc (quota re-hit?) — back to waiting"
  fi
  sleep 1800
done
