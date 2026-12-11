#!/usr/bin/env python3
"""9c: inspect raw geoid formats for CA/AZ in policies v3"""
import duckdb

RAW = "/Volumes/UIBE-tran/NFIP_tail/data/raw"
con = duckdb.connect()

print("Policies v3: CA geoids (first 8):")
print(con.execute(f"""
SELECT DISTINCT censusGeoid, LEFT(censusGeoid,6) AS first6
FROM read_parquet('{RAW}/NfipPoliciesV3.parquet')
WHERE propertyState = 'CA' LIMIT 8
""").fetchdf().to_string())

print("\nClaims v3: CA countyCode values (first 8):")
print(con.execute(f"""
SELECT DISTINCT countyCode FROM read_parquet('{RAW}/NfipClaimsV3.parquet')
WHERE state = 'CA' LIMIT 8
""").fetchdf().to_string())

print("\nClaims v3: AZ countyCode values:")
print(con.execute(f"""
SELECT DISTINCT countyCode FROM read_parquet('{RAW}/NfipClaimsV3.parquet')
WHERE state = 'AZ' LIMIT 8
""").fetchdf().to_string())
