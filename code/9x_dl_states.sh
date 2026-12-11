#!/bin/bash
# download low-res US states GeoJSON for figure basemaps (via local proxy)
set -e
URL="https://raw.githubusercontent.com/PublicaMundi/MappingAPI/master/data/geojson/us-states.json"
OUT="/Volumes/UIBE-tran/NFIP_tail/data/raw/us_states.json"
if [ -f "$OUT" ] && [ -s "$OUT" ]; then
  echo "already present: $OUT"
  exit 0
fi
curl -sS -x http://127.0.0.1:8086 -L --max-time 120 -o "$OUT" "$URL"
ls -la "$OUT"
head -c 200 "$OUT"
