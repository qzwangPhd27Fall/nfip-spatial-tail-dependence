#!/usr/bin/env python3
"""9d: claims v3 censusGeoid for CA — is the county segment reversed?"""
import duckdb

RAW = "/Volumes/UIBE-tran/NFIP_tail/data/raw"
con = duckdb.connect()

print("Claims v3: CA censusGeoid samples (countyCode alongside):")
print(con.execute(f"""
SELECT DISTINCT censusGeoid, countyCode, LEFT(censusGeoid,6) AS first6
FROM read_parquet('{RAW}/NfipClaimsV3.parquet')
WHERE state = 'CA' AND countyCode IS NOT NULL
LIMIT 12
""").fetchdf().to_string())

print("\nClaims v3: CA rows where countyCode valid (06037): geoid look:")
print(con.execute(f"""
SELECT censusGeoid FROM read_parquet('{RAW}/NfipClaimsV3.parquet')
WHERE state = 'CA' AND countyCode = '06037' LIMIT 5
""").fetchdf().to_string())
