#!/usr/bin/env python3
"""9a_t1fixes.py — verify fig4 CA/AZ values + print state-level diagnostics"""
import duckdb
import numpy as np
import pandas as pd

INT = "/Volumes/UIBE-tran/NFIP_tail/data/intermediate"
CLEAN = "/Volumes/UIBE-tran/NFIP_tail/data/clean"
RAW = "/Volumes/UIBE-tran/NFIP_tail/data/raw"
con = duckdb.connect()

svi = pd.read_csv(f"{RAW}/svi2020_us_county.csv")
svi["FIPS"] = svi.FIPS.astype(str).str.zfill(5)
svi = svi[["FIPS", "RPL_THEMES"]].dropna()
svi.columns = ["county_fips", "svi"]
county_tiv = con.execute(f"""
SELECT county_fips, tiv_bldg+tiv_cont AS tiv FROM read_parquet('{CLEAN}/master_county_year.parquet')
WHERE year = 2024
""").fetchdf()
county_tiv["county_fips"] = county_tiv.county_fips.astype(str).str.zfill(5)
ct = county_tiv.merge(svi, on="county_fips", how="left")
ct["state_fips"] = ct.county_fips.str[:2]
ct["hi"] = ct.tiv.where(ct.svi >= 0.75, 0.0)
share = ct.groupby("state_fips").apply(lambda g: g["hi"].sum() / g["tiv"].sum(), include_groups=False)

print("state high-SVI TIV share (SVI>=0.75), sorted desc:")
for s, v in share.sort_values(ascending=False).items():
    print(f"  {s}: {v*100:.1f}%")

# sanity: count matched counties per state
mt = ct.groupby("state_fips").agg(n=("county_fips", "count"), matched=("svi", "count"))
print("\ncounty match counts (top/bottom):")
print(mt.sort_values("matched", ascending=False).head(8).to_string())
print(mt.sort_values("matched").head(8).to_string())
