#!/usr/bin/env python3
"""9b: compare CA/AZ FIPS between master_county_year and SVI file"""
import duckdb
import pandas as pd

INT = "/Volumes/UIBE-tran/NFIP_tail/data/intermediate"
CLEAN = "/Volumes/UIBE-tran/NFIP_tail/data/clean"
RAW = "/Volumes/UIBE-tran/NFIP_tail/data/raw"
con = duckdb.connect()

cty = con.execute(f"""
SELECT DISTINCT county_fips FROM read_parquet('{CLEAN}/master_county_year.parquet')
WHERE county_fips LIKE '06%' OR county_fips LIKE '04%'
ORDER BY county_fips
""").fetchdf()
print("master_county_year CA/AZ FIPS (first 12):")
print(cty.county_fips.astype(str).head(12).tolist())
print("...", cty.county_fips.astype(str).tail(6).tolist())

svi = pd.read_csv(f"{RAW}/svi2020_us_county.csv")
print("\nSVI raw FIPS column dtype:", svi["FIPS"].dtype)
print("SVI CA/AZ rows (first 10 raw values):")
mask = svi["FIPS"].astype(str).str.zfill(5).str[:2].isin(["06", "04"])
print(svi.loc[mask, "FIPS"].head(10).tolist())
print("count:", mask.sum())
print("\nSVI column names:", list(svi.columns)[:12])
