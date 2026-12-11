#!/usr/bin/env python3
"""
1a_CleanClaims.py

Clean NFIP Claims v3 -> county-year panel of loss aggregates.

Decisions (see notes/decisions_log.md):
- Unit of analysis: county-year (composite key: countyCode[5FIPS] + yearOfLoss)
- Window: 1990-2024 (2025-26 partial years excluded from estimation; kept for
  descriptive tail check in 1c)
- Territories (PR/GU/VI/AS/MP/...) excluded: main analysis = 50 states + DC
- Loss metric: paid = COALESCE(bldg,0)+COALESCE(contents,0); ICC kept separate
- Coverage attached to claims is NOT exposure (exposure comes from Policies)

Input:
- data/raw/NfipClaimsV3.parquet

Output:
- data/intermediate/claims_county_year.parquet  (county-year loss aggregates)
- data/intermediate/claims_event_year.parquet   (state-year event aggregates)

Date: 2026-12-11
"""
import duckdb

RAW = "/Volumes/UIBE-tran/NFIP_tail/data/raw"
INT = "/Volumes/UIBE-tran/NFIP_tail/data/intermediate"
TERRITORIES = "'PR','GU','VI','AS','MP','FM','MH','PW'"

con = duckdb.connect()
con.execute("SET memory_limit='6GB'")

def log_filter(label, n):
    print(f"[{label}] N = {n:,}")

n_raw = con.execute(f"SELECT COUNT(*) FROM read_parquet('{RAW}/NfipClaimsV3.parquet')").fetchone()[0]
log_filter("raw claims", n_raw)

# duplicate id check
n_ids = con.execute(f"SELECT COUNT(*) FROM read_parquet('{RAW}/NfipClaimsV3.parquet')").fetchone()[0]
n_unique_ids = con.execute(
    f"SELECT COUNT(DISTINCT id) FROM read_parquet('{RAW}/NfipClaimsV3.parquet')"
).fetchone()[0]
print(f"unique id: {n_unique_ids:,} / rows {n_ids:,} -> dup share {1-n_unique_ids/n_ids:.4f}")

print("\n=== build fips -> state majority-vote mapping ===")
con.execute(f"""
CREATE OR REPLACE TABLE fips_state_map AS
SELECT fips, state FROM (
  SELECT
    LPAD(CAST(countyCode AS VARCHAR),5,'0') AS fips,
    state,
    COUNT(*) AS n,
    ROW_NUMBER() OVER (PARTITION BY LPAD(CAST(countyCode AS VARCHAR),5,'0') ORDER BY COUNT(*) DESC) AS rn
  FROM read_parquet('{RAW}/NfipClaimsV3.parquet')
  WHERE countyCode IS NOT NULL AND state IS NOT NULL AND state <> ''
    AND state NOT IN ({TERRITORIES})
  GROUP BY 1,2
) WHERE rn = 1
""")
n_map = con.execute("SELECT COUNT(*) FROM fips_state_map").fetchone()[0]
print(f"fips->state mapping rows: {n_map:,}")

print("\n=== build county-year panel ===")
con.execute(f"""
CREATE OR REPLACE TABLE claims_cy AS
SELECT
  c.fips AS county_fips,
  m.state,
  c.year,
  c.n_claims, c.n_paid_claims, c.paid_bldg, c.paid_cont, c.paid_total, c.paid_icc,
  c.coverage_on_claims, c.n_flood_events, c.n_event_designations
FROM (
  SELECT
    LPAD(CAST(countyCode AS VARCHAR),5,'0') AS fips,
    yearOfLoss AS year,
    COUNT(*) AS n_claims,
    COUNT(*) FILTER (WHERE COALESCE(amountPaidOnBuildingClaim,0)+COALESCE(amountPaidOnContentsClaim,0) > 0) AS n_paid_claims,
    SUM(COALESCE(amountPaidOnBuildingClaim,0)) AS paid_bldg,
    SUM(COALESCE(amountPaidOnContentsClaim,0)) AS paid_cont,
    SUM(COALESCE(amountPaidOnBuildingClaim,0)+COALESCE(amountPaidOnContentsClaim,0)) AS paid_total,
    SUM(COALESCE(amountPaidOnIncreasedCostOfComplianceClaim,0)) AS paid_icc,
    SUM(COALESCE(totalBuildingInsuranceCoverage,0)+COALESCE(totalContentsInsuranceCoverage,0)) AS coverage_on_claims,
    COUNT(DISTINCT floodEvent) AS n_flood_events,
    COUNT(DISTINCT eventDesignationNumber) AS n_event_designations
  FROM read_parquet('{RAW}/NfipClaimsV3.parquet')
  WHERE countyCode IS NOT NULL
    AND yearOfLoss >= 1990 AND yearOfLoss <= 2024
  GROUP BY 1, 2
) c
JOIN fips_state_map m ON c.fips = m.fips
""")
n_cy = con.execute("SELECT COUNT(*) FROM claims_cy").fetchone()[0]
log_filter("county-year rows (1990-2024, 50 states+DC)", n_cy)

# uniqueness assertion
n_dup = con.execute("SELECT COUNT(*) FROM (SELECT county_fips, year, COUNT(*) c FROM claims_cy GROUP BY 1,2 HAVING c>1)").fetchone()[0]
assert n_dup == 0, f"duplicate county-year rows: {n_dup}"
print("uniqueness (county_fips, year): OK")

# missing key values
n_null = con.execute("SELECT COUNT(*) FROM claims_cy WHERE county_fips IS NULL OR state IS NULL OR year IS NULL").fetchone()[0]
print(f"null keys: {n_null}")

# save
con.execute(f"COPY claims_cy TO '{INT}/claims_county_year.parquet' (FORMAT PARQUET)")
print(f"saved {n_cy:,} rows -> claims_county_year.parquet")

print("\n=== summary sanity ===")
s = con.execute("""
SELECT
  COUNT(DISTINCT county_fips) AS n_counties,
  COUNT(DISTINCT state) AS n_states,
  MIN(year) AS y_min, MAX(year) AS y_max,
  SUM(n_claims) AS total_claims,
  ROUND(SUM(paid_total)/1e9, 2) AS total_paid_bn
FROM claims_cy
""").fetchone()
print(f"counties: {s[0]:,} | states: {s[1]} | years: {s[2]}-{s[3]} | claims: {s[4]:,} | paid_total: ${s[5]}B")

print("\n=== top 10 states by paid_total ===")
for r in con.execute("""
  SELECT state, ROUND(SUM(paid_total)/1e9,2) AS paid_bn, SUM(n_claims) AS n
  FROM claims_cy GROUP BY 1 ORDER BY 2 DESC LIMIT 10
""").fetchall():
    print(f"  {r[0]}: ${r[1]}B ({r[2]:,} claims)")

print("\n=== event-level table (state-year) ===")
con.execute(f"""
CREATE OR REPLACE TABLE claims_sy_event AS
SELECT
  m.state,
  c.yearOfLoss AS year,
  c.eventDesignationNumber,
  c.n_claims,
  c.paid_total
FROM (
  SELECT
    LPAD(CAST(countyCode AS VARCHAR),5,'0') AS fips,
    yearOfLoss,
    eventDesignationNumber,
    COUNT(*) AS n_claims,
    SUM(COALESCE(amountPaidOnBuildingClaim,0)+COALESCE(amountPaidOnContentsClaim,0)) AS paid_total
  FROM read_parquet('{RAW}/NfipClaimsV3.parquet')
  WHERE countyCode IS NOT NULL
    AND yearOfLoss >= 1990 AND yearOfLoss <= 2024
    AND eventDesignationNumber IS NOT NULL
  GROUP BY 1, 2, 3
) c
JOIN fips_state_map m ON c.fips = m.fips
""")
n_ev = con.execute("SELECT COUNT(*) FROM claims_sy_event").fetchone()[0]
con.execute(f"COPY claims_sy_event TO '{INT}/claims_event_state_year.parquet' (FORMAT PARQUET)")
print(f"saved {n_ev:,} rows -> claims_event_state_year.parquet")

print("\nDONE")
