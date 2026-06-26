#!/bin/zsh
# Download the 12-part InHARD archive from Zenodo (record 4003541), ~50 GB total.
# Resumable: re-running resumes partial parts via curl -C -.
set -e
DEST="/Users/zacharywilson/Developer/HAR/data/_archives"
mkdir -p "$DEST"
for i in $(seq -w 1 12); do
  part="01-InHARD.7z.0$i"
  url="https://zenodo.org/records/4003541/files/${part}?download=1"
  echo "=== $(date '+%H:%M:%S') downloading $part ==="
  curl -L -C - --retry 5 --retry-delay 10 -o "$DEST/$part" "$url"
  df -h /Users/zacharywilson/Developer | tail -1
done
echo "=== ALL PARTS DOWNLOADED $(date '+%H:%M:%S') ==="
