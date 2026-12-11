#!/usr/bin/env python3
"""9k: validate policies_county_year county codes against claims' valid set"""
import duckdb

INT = "/Volumes/UIBE-tran/NFIP_tail/data/intermediate"
RAW = "/Volumes/UIBE-tran/NFIP_tail/data/raw"
con = duckdb.connect()

valid = con.execute(f"""
SELECT DISTINCT countyCode FROM read_parquet('{RAW}/NfipClaimsV3.parquet')
WHERE countyCode IS NOT NULL AND LENGTH(countyCode)=5
""").fetchdf()["countyCode"].tolist()
vset = set(valid)

rows = con.execute(f"""
SELECT DISTINCT county_fips, state_fips FROM read_parquet('{INT}/policies_county_year.parquet')
""").fetchdf()
rows["ok"] = rows.county_fips.isin(vset)
tot = len(rows); good = int(rows.ok.sum())
print(f"distinct county-year counties: {tot:,} | valid: {good:,} ({good/tot*100:.1f}%)")
bad = rows[~rows.ok]
print(f"\ninvalid counties ({len(bad)}):")
print(bad.groupby("state_fips")["county_fips"].apply(lambda x: list(x)[:6]).to_string())

# check the 7 fixed states specifically
for s in ("01", "02", "04", "05", "06", "08", "09"):
    sub = rows[rows.state_fips == s]
    print(f"  {s}: {int(sub.ok.sum())}/{len(sub)} valid")
