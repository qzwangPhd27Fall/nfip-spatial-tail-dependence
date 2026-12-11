#!/usr/bin/env python3
"""9l: the decisive test — SVI join coverage with the rebuilt policies file"""
import duckdb
import pandas as pd

INT = "/Volumes/UIBE-tran/NFIP_tail/data/intermediate"
CLEAN = "/Volumes/UIBE-tran/NFIP_tail/data/clean"
RAW = "/Volumes/UIBE-tran/NFIP_tail/data/raw"
con = duckdb.connect()

# rebuild master_county_year the way 2a does (policies_county_year LEFT JOIN claims)
con.execute(f"""
CREATE OR REPLACE TABLE mcy AS
SELECT
  p.county_fips, p.state_fips, p.year,
  p.n_policies, p.premium, p.tiv_bldg, p.tiv_cont
FROM read_parquet('{INT}/policies_county_year.parquet') p
WHERE p.county_fips IS NOT NULL
""")

svi = pd.read_csv(f"{RAW}/svi2020_us_county.csv")
svi["FIPS"] = svi.FIPS.astype(str).str.zfill(5)
svi = svi[["FIPS", "RPL_THEMES"]].dropna()
svi.columns = ["county_fips", "svi"]

ct = con.execute("SELECT county_fips, state_fips, SUM(tiv_bldg+tiv_cont) AS tiv FROM mcy WHERE year=2024 GROUP BY 1,2").fetchdf()
ct["county_fips"] = ct.county_fips.astype(str).str.zfill(5)
ct24 = ct.merge(svi, on="county_fips", how="left")
mt = ct24.groupby("state_fips").agg(n=("county_fips", "count"), matched=("svi", "count"))
print("county-level SVI match by state (2024 TIV rows):")
print(mt.to_string())
print(f"\ntotal counties: {len(ct24)} | matched: {int(ct24.svi.notna().sum())} "
      f"({ct24.svi.notna().mean()*100:.1f}%)")
print(f"TIV share matched: {ct24.loc[ct24.svi.notna(),'tiv'].sum()/ct24.tiv.sum()*100:.1f}%")
# the 7 states
for s in ("01","02","04","05","06","08","09"):
    sub = ct24[ct24.state_fips == s]
    print(f"  {s}: matched {int(sub.svi.notna().sum())}/{len(sub)}")
