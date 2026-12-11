#!/usr/bin/env python3
"""9g: AZ policies geoid vs true county (from claims countyCode)"""
import duckdb

RAW = "/Volumes/UIBE-tran/NFIP_tail/data/raw"
INT = "/Volumes/UIBE-tran/NFIP_tail/data/intermediate"
con = duckdb.connect()

true = con.execute("""
SELECT DISTINCT countyCode AS cc, LEFT(countyCode,2) AS st
FROM read_parquet('/Volumes/UIBE-tran/NFIP_tail/data/raw/NfipClaimsV3.parquet')
WHERE state = 'AZ' AND countyCode IS NOT NULL
ORDER BY cc
""").fetchdf()
print("true AZ county codes from claims:", true.cc.tolist())

geo = con.execute("""
SELECT DISTINCT censusGeoid AS g
FROM read_parquet('/Volumes/UIBE-tran/NFIP_tail/data/raw/NfipPoliciesV3.parquet')
WHERE propertyState = 'AZ' LIMIT 15
""").fetchdf()
print("\nAZ policies geoids:")
for g in geo.g:
    print(f"  {g}  -> SUBSTR(3,3)={g[2:5]}  reverse={g[2:5][::-1]}")
