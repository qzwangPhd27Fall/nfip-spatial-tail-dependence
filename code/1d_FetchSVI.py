#!/usr/bin/env python3
"""
1d_FetchSVI.py (v3)

Fetch CDC/ATSDR SVI 2020 county-level data.
The SVI pages have moved: follow current page at
https://www.atsdr.cdc.gov/place-health/php/svi/svi-data-documentation-download.html

Output:
- data/raw/svi2020_us_county.csv
Date: 2026-12-11
"""
import csv
import io
import re
import urllib.request

OUT = "/Volumes/UIBE-tran/NFIP_tail/data/raw/svi2020_us_county.csv"
UA = {"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7)"}

def fetch(url, timeout=120):
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()

page = fetch("https://www.atsdr.cdc.gov/place-health/php/svi/svi-data-documentation-download.html").decode("utf-8", "ignore")
print("page bytes:", len(page))
links = sorted(set(re.findall(r'href="([^"]+)"', page)))
cand = [l for l in links if re.search(r'\.(csv|xlsx|zip)', l, re.I)]
print(f"file links ({len(cand)}):")
for l in cand:
    print("  ", l)

target = None
for l in cand:
    if re.search(r'2020.*county|county.*2020', l, re.I):
        target = l
        break

if target is None:
    print("\nno 2020 county file; aborting for manual inspection")
    raise SystemExit(1)

url = target if target.startswith("http") else "https://www.atsdr.cdc.gov" + target
print(f"\ndownloading: {url}")
data = fetch(url, timeout=600)
with open(OUT, "wb") as f:
    f.write(data)
print(f"saved {len(data):,} bytes -> {OUT}")

if url.lower().endswith(".csv"):
    txt = data.decode("utf-8", "ignore")
    rows = list(csv.reader(io.StringIO(txt)))
    print(f"rows: {len(rows):,} | cols: {len(rows[0])}")
    print("header sample:", rows[0][:10])
    print("row1 sample:", rows[1][:10])
print("DONE")
