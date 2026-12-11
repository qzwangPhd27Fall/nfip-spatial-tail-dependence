#!/usr/bin/env python3
"""
1e_FetchSVI.py — direct URL attempts for CDC SVI 2020 county CSV.
"""
import os
import urllib.request

OUT = "/Volumes/UIBE-tran/NFIP_tail/data/raw/svi2020_us_county.csv"
UA = {"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36"}

CANDIDATES = [
    "https://svi.cdc.gov/Documents/Data/2020/SVI2020_US_county.csv",
    "https://svi.cdc.gov/Documents/Data/2020/SVI2020_US.csv",
    "https://www.atsdr.cdc.gov/place-health/media/pdfs/2024/SVI2020_US_county.csv",
    "https://www.atsdr.cdc.gov/placeandhealth/svi/documentation/SVI2020Documentation_08.05.22.pdf",
]

for url in CANDIDATES:
    try:
        req = urllib.request.Request(url, headers=UA)
        with urllib.request.urlopen(req, timeout=90) as r:
            data = r.read()
        head = data[:300].decode("utf-8", "ignore")
        is_csv = head.lstrip().startswith(("ST", "FIPS", "STATE", "\ufeff", "Location"))
        print(f"200 OK ({len(data):,} bytes) csv-like={is_csv} | {url}")
        if is_csv:
            with open(OUT, "wb") as f:
                f.write(data)
            print(f"SAVED -> {OUT}")
            break
    except Exception as e:
        print(f"FAIL {type(e).__name__} | {url}")

print("exists:", os.path.exists(OUT))
