#!/usr/bin/env python3
"""
0b_InspectPolicies.py (v2)

Inspect NFIP Policies v3: no countyCode column -> county FIPS must come
from censusGeoid. Verify geoid format, propertyState, dates, exposure fields.

Input: data/raw/NfipPoliciesV3.parquet
Date: 2026-12-11
"""
import duckdb

RAW = "/Volumes/UIBE-tran/NFIP_tail/data/raw"
con = duckdb.connect()
con.execute("SET memory_limit='6GB'")

print("--- censusGeoid format ---")
g = con.execute(f"""
SELECT
  MIN(length(censusGeoid)) AS min_len,
  MAX(length(censusGeoid)) AS max_len,
  COUNT(*) FILTER (WHERE censusGeoid IS NULL) AS null_geoid
FROM read_parquet('{RAW}/NfipPoliciesV3.parquet')
""").fetchone()
print(f"geoid length min/max: {g[0]}..{g[1]} | null: {g[2]:,}")

for r in con.execute(f"""
SELECT length(censusGeoid) len, COUNT(*) n
FROM read_parquet('{RAW}/NfipPoliciesV3.parquet')
GROUP BY 1 ORDER BY 2 DESC LIMIT 8
""").fetchall():
    print(f"  len {r[0]}: {r[1]:,}")

print("\nsample geoids:")
for r in con.execute(f"""
SELECT DISTINCT censusGeoid FROM read_parquet('{RAW}/NfipPoliciesV3.parquet')
WHERE censusGeoid IS NOT NULL LIMIT 8
""").fetchall():
    print("  ", r[0])

print("\n--- propertyState ---")
for r in con.execute(f"""
SELECT propertyState, COUNT(*) n FROM read_parquet('{RAW}/NfipPoliciesV3.parquet')
GROUP BY 1 ORDER BY 2 DESC LIMIT 12
""").fetchall():
    print(f"  {r[0]}: {r[1]:,}")

print("\n--- dates ---")
d = con.execute(f"""
SELECT MIN(policyEffectiveDate), MAX(policyEffectiveDate),
       MIN(policyTerminationDate), MAX(policyTerminationDate)
FROM read_parquet('{RAW}/NfipPoliciesV3.parquet')
""").fetchone()
print(f"effective: {d[0]} .. {d[1]} | termination: {d[2]} .. {d[3]}")

print("\n--- year distribution of effective date ---")
for r in con.execute(f"""
SELECT year(policyEffectiveDate) y, COUNT(*) n, SUM(policyCount) pc
FROM read_parquet('{RAW}/NfipPoliciesV3.parquet')
WHERE year(policyEffectiveDate) >= 1990
GROUP BY 1 ORDER BY 1
""").fetchall():
    print(f"  {r[0]}: {r[1]:,} rows | policyCount {r[2]:,}")

print("\n--- policyCount stats ---")
pc = con.execute(f"""
SELECT MIN(policyCount), MAX(policyCount), AVG(policyCount), MEDIAN(policyCount),
       COUNT(*) FILTER (WHERE policyCount IS NULL) AS null_pc
FROM read_parquet('{RAW}/NfipPoliciesV3.parquet')
""").fetchone()
print(f"policyCount min/max/avg/med: {pc[0]} / {pc[1]} / {pc[2]:.2f} / {pc[3]} | null: {pc[4]:,}")

print("\n--- exposure field coverage (1990+) ---")
cov = con.execute(f"""
SELECT
  COUNT(*) FILTER (WHERE totalInsurancePremiumOfThePolicy IS NOT NULL) AS prem,
  COUNT(*) FILTER (WHERE totalBuildingInsuranceCoverage IS NOT NULL) AS bldg,
  COUNT(*) FILTER (WHERE totalContentsInsuranceCoverage IS NOT NULL) AS cont,
  COUNT(*) AS tot
FROM read_parquet('{RAW}/NfipPoliciesV3.parquet')
WHERE year(policyEffectiveDate) >= 1990
""").fetchone()
print(f"premium: {cov[0]:,} | bldg cov: {cov[1]:,} | cont cov: {cov[2]:,} | total: {cov[3]:,}")

print("\n--- occupancyType (top 10) ---")
for r in con.execute(f"""
SELECT occupancyType, COUNT(*) n FROM read_parquet('{RAW}/NfipPoliciesV3.parquet')
GROUP BY 1 ORDER BY 2 DESC LIMIT 10
""").fetchall():
    print(f"  {r[0]}: {r[1]:,}")

print("\n--- sample row ---")
r = con.execute(f"""
SELECT policyCount, propertyState, censusGeoid, policyEffectiveDate, policyTerminationDate,
       totalInsurancePremiumOfThePolicy, totalBuildingInsuranceCoverage,
       totalContentsInsuranceCoverage, occupancyType
FROM read_parquet('{RAW}/NfipPoliciesV3.parquet') LIMIT 3
""").fetchall()
for x in r:
    print("  ", x)

print("\nDONE")
