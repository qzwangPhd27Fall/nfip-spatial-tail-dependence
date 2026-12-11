#!/usr/bin/env python3
"""
9j_RebuildPoliciesCounty.py — single-pass rebuild of policies_county_year

Single scan of Policies v3. County FIPS per row:
  county_fips = suf_map.cc  (geoid suffix crosswalk via claims, all states)
  fallback (unmatched): state_fips || SUBSTR(geoid,3,3)
    (AL special: REVERSE(SUBSTR(geoid,4,2)) because its county segment is reversed)
"""
import duckdb

RAW = "/Volumes/UIBE-tran/NFIP_tail/data/raw"
INT = "/Volumes/UIBE-tran/NFIP_tail/data/intermediate"
con = duckdb.connect()

con.execute(f"""
CREATE OR REPLACE TABLE geoid_map AS
SELECT state, censusGeoid, RIGHT(censusGeoid,6) AS suf6, countyCode
FROM read_parquet('{RAW}/NfipClaimsV3.parquet')
WHERE countyCode IS NOT NULL AND LENGTH(countyCode)=5 AND censusGeoid IS NOT NULL
""")
con.execute(f"""
CREATE OR REPLACE TABLE suf_map AS
SELECT state, suf6, MAX(countyCode) AS cc
FROM geoid_map GROUP BY 1,2
""")

con.execute(f"""
CREATE OR REPLACE TABLE state_map AS
SELECT DISTINCT state, LEFT(county_fips,2) AS state_fips
FROM read_parquet('{INT}/claims_county_year.parquet')
""")

con.execute(f"""
CREATE OR REPLACE TABLE pol_cy AS
SELECT
  COALESCE(
    sm.cc,
    CASE WHEN p.propertyState = 'AL' THEN sm2.state_fips || LPAD(REVERSE(SUBSTR(p.censusGeoid,4,2)),3,'0')
         ELSE sm2.state_fips || SUBSTR(p.censusGeoid,3,3)
    END
  ) AS county_fips,
  LEFT(COALESCE(sm.cc, sm2.state_fips), 2) AS state_fips,
  year(p.policyEffectiveDate) AS year,
  SUM(p.policyCount) AS n_policies,
  SUM(CASE WHEN p.occupancyType IN (1,2,3) THEN p.policyCount ELSE 0 END) AS n_policies_res,
  SUM(p.totalInsurancePremiumOfThePolicy) AS premium,
  SUM(p.totalBuildingInsuranceCoverage) AS tiv_bldg,
  SUM(CASE WHEN p.occupancyType IN (1,2,3) THEN p.totalBuildingInsuranceCoverage ELSE 0 END) AS tiv_bldg_res,
  SUM(p.totalContentsInsuranceCoverage) AS tiv_cont
FROM read_parquet('{RAW}/NfipPoliciesV3.parquet') p
LEFT JOIN state_map sm2 ON p.propertyState = sm2.state
LEFT JOIN suf_map sm ON p.propertyState = sm.state AND RIGHT(p.censusGeoid,6) = sm.suf6
WHERE year(p.policyEffectiveDate) BETWEEN 2009 AND 2024
GROUP BY 1,2,3
""")
n = con.execute("SELECT COUNT(*) FROM pol_cy").fetchone()[0]
print(f"county-year rows: {n:,}")

con.execute("CREATE OR REPLACE TABLE valid_cc AS SELECT DISTINCT state, countyCode FROM geoid_map")
con.execute("""
CREATE OR REPLACE TABLE pol_ok AS
SELECT p.county_fips, p.state_fips, v.countyCode IS NOT NULL AS ok
FROM (SELECT DISTINCT county_fips, state_fips FROM pol_cy) p
LEFT JOIN valid_cc v ON p.state_fips = v.state AND p.county_fips = v.countyCode
""")
tot = con.execute("SELECT COUNT(*) FROM pol_ok").fetchone()[0]
good = con.execute("SELECT COUNT(*) FROM pol_ok WHERE ok").fetchone()[0]
print(f"distinct counties: {tot:,} | valid: {good:,} ({good/tot*100:.1f}%)")
for r in con.execute("SELECT state_fips, COUNT(*), SUM(ok::INT) FROM pol_ok GROUP BY 1 ORDER BY 1").fetchall():
    pct = r[2] / max(r[1], 1) * 100
    if pct < 99:
        print(f"  LOW COVERAGE {r[0]}: {r[2]}/{r[1]} ({pct:.1f}%)")

con.execute(f"COPY pol_cy TO '{INT}/policies_county_year.parquet' (FORMAT PARQUET)")
print("wrote policies_county_year.parquet")
print("DONE")
