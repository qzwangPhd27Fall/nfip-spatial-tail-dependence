#!/usr/bin/env python3
"""
1b_FetchCPI.py (v2)

CPI-U annual deflator with fallback chain:
  1. World Bank FP.CPI.TOTL (USA) - JSON API, usually reachable
  2. FRED CPIAUCSL via proxy
  3. BLS CUUR0000SA0 via proxy

Only ratios matter for deflation, so any consistent CPI-U series is fine.
Output: data/raw/cpi_annual_2024index.csv
"""
import csv
import io
import json
import urllib.request

OUT = "/Volumes/UIBE-tran/NFIP_tail/data/raw/cpi_annual_2024index.csv"
PROXY = "http://127.0.0.1:8086"
UA = {"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7)"}

def fetch(url, proxy=False, timeout=45):
    if proxy:
        opener = urllib.request.build_opener(
            urllib.request.ProxyHandler({"http": PROXY, "https": PROXY})
        )
    else:
        opener = urllib.request.build_opener()
    req = urllib.request.Request(url, headers=UA)
    with opener.open(req, timeout=timeout) as r:
        return r.read().decode("utf-8")

def wb_cpi():
    url = ("https://api.worldbank.org/v2/country/USA/indicator/FP.CPI.TOTL"
           "?format=json&per_page=100")
    data = json.loads(fetch(url))
    yearly = {}
    for row in data[1]:
        if row["value"] is not None:
            yearly[int(row["date"])] = float(row["value"])
    return yearly

def fred_cpi(proxy=False):
    txt = fetch("https://fred.stlouisfed.org/graph/fredgraph.csv?id=CPIAUCSL", proxy=proxy)
    rows = list(csv.reader(io.StringIO(txt)))
    yearly = {}
    for date_s, val_s in rows[1:]:
        if not val_s or val_s == ".":
            continue
        y = int(date_s[:4])
        yearly.setdefault(y, []).append(float(val_s))
    return {y: sum(v)/len(v) for y, v in yearly.items()}

def bls_cpi(proxy=False):
    txt = fetch("https://download.bls.gov/pub/time.series/cu/cu.data.1.AllItems", proxy=proxy)
    yearly = {}
    for line in txt.splitlines():
        p = line.split()
        if len(p) < 4:
            continue
        if p[0] == "CUUR0000SA0" and p[2] == "M13":
            try:
                yearly[int(p[1])] = float(p[3])
            except ValueError:
                pass
    return yearly

yearly, src = None, ""
chain = [
    ("WorldBank-direct", lambda: wb_cpi()),
    ("FRED-proxy", lambda: fred_cpi(proxy=True)),
    ("BLS-proxy", lambda: bls_cpi(proxy=True)),
]
for name, fn in chain:
    try:
        yearly = fn()
        if yearly and len(yearly) >= 30:
            src = name
            break
    except Exception as e:
        print(f"{name} failed: {e}")

if not yearly:
    raise SystemExit("CPI fetch failed from all sources")

base = yearly[2024]
with open(OUT, "w") as f:
    w = csv.writer(f)
    w.writerow(["year", "cpi_annual_avg", "deflator_2024"])
    for y in sorted(yearly):
        w.writerow([y, round(yearly[y], 2), round(base / yearly[y], 4)])

print(f"CPI source: {src} | years {min(yearly)}-{max(yearly)} | base2024={base:.2f}")
for y in (1990, 2005, 2017, 2024):
    if y in yearly:
        print(f"  {y}: {yearly[y]:.1f} | deflator {base/yearly[y]:.4f}")
print(f"saved -> {OUT}")
