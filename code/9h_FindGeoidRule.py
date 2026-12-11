#!/usr/bin/env python3
"""
9h_FindGeoidRule.py — data-driven per-state parse rule for policies geoid

For each single-digit state: collect valid county codes from claims,
collect distinct policies geoids, and brute-force parse rules
(position, length, transform) to find the rule mapping geoids to valid
counties with maximal coverage. Prints the winning rule per state.
"""
import duckdb
from itertools import product

RAW = "/Volumes/UIBE-tran/NFIP_tail/data/raw"
con = duckdb.connect()

SINGLE = ["AL", "AK", "AZ", "AR", "CA", "CO", "CT"]

def transform(seg, tr):
    if tr == "identity":
        return seg
    if tr == "reverse":
        return seg[::-1]
    if tr == "strip0":
        return seg.strip("0") or "0"
    if tr == "rev_strip0":
        return seg[::-1].strip("0") or "0"
    return seg

for st in SINGLE:
    valid = set(con.execute(f"""
    SELECT DISTINCT countyCode FROM read_parquet('{RAW}/NfipClaimsV3.parquet')
    WHERE state = '{st}' AND countyCode IS NOT NULL AND LENGTH(countyCode) = 5
    """).fetchdf()["countyCode"].tolist())
    geoids = con.execute(f"""
    SELECT DISTINCT censusGeoid FROM read_parquet('{RAW}/NfipPoliciesV3.parquet')
    WHERE propertyState = '{st}' AND LENGTH(censusGeoid) >= 10 LIMIT 400
    """).fetchdf()["censusGeoid"].tolist()
    sp = next(iter({v[:2] for v in valid}), "??")
    best = None
    for pos, ln in product(range(2, 6), range(2, 4)):
        for tr in ("identity", "reverse", "strip0", "rev_strip0"):
            ok = 0
            for g in geoids:
                seg = transform(g[pos:pos + ln], tr)
                cc = sp + seg.zfill(3)[-3:]
                if cc in valid:
                    ok += 1
            cov = ok / len(geoids) if geoids else 0
            if best is None or cov > best[0]:
                best = (cov, pos, ln, tr)
    print(f"{st}: valid={len(valid)} geoids={len(geoids)} | rule pos={best[1]} len={best[2]} tr={best[3]} cov={best[0]*100:.1f}%")
