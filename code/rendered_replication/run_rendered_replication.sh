#!/usr/bin/env bash
set -u
if [ $# -lt 4 ]; then
    echo "Usage: bash run_rendered_replication.sh <output_dir> <starting_url> <site_name> <max_responses> [delay_s=1] [parallel_pages=8]"
    exit 1
fi
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT="$(realpath -m "$1")"; DELAY="${5:-1}"; PARALLEL="${6:-8}"
awk -v d="$DELAY" 'BEGIN{exit !(d>=1)}' || { echo "delay_s must be at least 1"; exit 1; }
[ -e "$OUT" ] && { echo "$OUT already exists"; exit 1; }
mkdir -p "$OUT"
docker run --rm --ipc=host -v "$HERE":/code:ro -v "$OUT":/out \
    -e URL="$2" -e SITE="$3" -e MAX="$4" -e DELAY="$DELAY" -e PARALLEL="$PARALLEL" -e OWNER="$(id -u):$(id -g)" \
    mcr.microsoft.com/playwright/python:v1.49.0-noble bash -c '
pip install -q --break-system-packages playwright==1.49.0 scrapy scrapy-playwright lxml
python3 /code/rendered_replication.py "$URL" "$SITE" "$MAX" /out "$DELAY" "$PARALLEL"
chown -R "$OWNER" /out'
