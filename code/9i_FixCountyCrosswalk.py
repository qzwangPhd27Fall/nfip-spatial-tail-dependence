#!/usr/bin/env python3
"""
9i_FixCountyCrosswalk.py (v2 — optimized, 7 states only)

Only rows of the 7 single-digit states need the geoid crosswalk;
all other states' county derivation (SUBSTR(geoid,3,3)) is correct.
Crosswalk: join policies to claims on (propertyState, RIGHT(censusGeoid,6)).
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
print("suffix map rows:", con.execute("SELECT COUNT(*) FROM suf_map").fetchone()[0])

con.execute(f"""
CREATE OR REPLACE TABLE pol_geo AS
SELECT propertyState AS state, censusGeoid, RIGHT(censusGeoid,6) AS suf6,
       policyEffectiveDate, policyCount, occupancyType,
       totalInsurancePremiumOfThePolicy AS premium,
       totalBuildingInsuranceCoverage AS tivb, totalContentsInsuranceCoverage AS tivc
FROM read_parquet('{RAW}/NfipPoliciesV3.parquet')
WHERE year(policyEffectiveDate) BETWEEN 2009 AND 2024
  AND propertyState IN ('AL','AK','AZ','AR','CA','CO','CT')
""")
print("single-digit-state policy rows:", con.execute("SELECT COUNT(*) FROM pol_geo").fetchone()[0])

con.execute(f"""
CREATE OR REPLACE TABLE pol_fixed AS
SELECT
  p.*,
  COALESCE(
    sm.cc,
    CASE WHEN p.state = 'AL' THEN '01' || LPAD(REVERSE(SUBSTR(p.censusGeoid,4,2)),3,'0')
         ELSE LEFT(sm2.cc,2) || LPAD(SUBSTR(p.censusGeoid,3,2),3,'0')
    END
  ) AS county_fips
FROM pol_geo p
LEFT JOIN suf_map sm ON p.state = sm.state AND p.suf6 = sm.suf6
LEFT JOIN (SELECT state, MAX(countyCode) AS cc FROM geoid_map GROUP BY 1) sm2 ON p.state = sm2.state
""")

con.execute("CREATE OR REPLACE TABLE valid_cc AS SELECT DISTINCT state, countyCode FROM geoid_map")
con.execute("""
CREATE OR REPLACE TABLE pol_ok AS
SELECT p.*, (v.countyCode IS NOT NULL) AS ok
FROM pol_fixed p LEFT JOIN valid_cc v ON p.state = v.state AND p.county_fips = v.countyCode
""")
tot = con.execute("SELECT COUNT(*) FROM pol_ok").fetchone()[0]
good = con.execute("SELECT COUNT(*) FROM pol_ok WHERE ok").fetchone()[0]
print(f"rows: {tot:,} | valid-county: {good:,} ({good/tot*100:.1f}%)")
for r in con.execute("SELECT state, COUNT(*), SUM(ok::INT) FROM pol_ok GROUP BY state ORDER BY state").fetchall():
    print(f"  {r[0]}: {r[2]}/{r[1]} ({r[2]/max(r[1],1)*100:.1f}%)")

con.execute(f"""
CREATE OR REPLACE TABLE pol_cy_fixed AS
SELECT
  county_fips,
  LEFT(county_fips,2) AS state_fips,
  year(policyEffectiveDate) AS year,
  SUM(policyCount) AS n_policies,
  SUM(CASE WHEN occupancyType IN (1,2,3) THEN policyCount ELSE 0 END) AS n_policies_res,
  SUM(premium) AS premium,
  SUM(tivb) AS tiv_bldg,
  SUM(CASE WHEN occupancyType IN (1,2,3) THEN tivb ELSE 0 END) AS tiv_bldg_res,
  SUM(tivc) AS tiv_cont
FROM pol_fixed
GROUP BY 1,2,3
""")
print("fixed county-year rows:", con.execute("SELECT COUNT(*) FROM pol_cy_fixed").fetchone()[0])

# other states (original derivation is correct for 2-digit states)
con.execute(f"""
CREATE OR REPLACE TABLE state_map AS
SELECT DISTINCT state, LEFT(county_fips,2) AS state_fips
FROM read_parquet('{INT}/claims_county_year.parquet')
""")
con.execute(f"""
CREATE OR REPLACE TABLE pol_cy AS
SELECT
  sm.state_fips || SUBSTR(p.censusGeoid,3,3) AS county_fips,
  sm.state_fips,
  year(p.policyEffectiveDate) AS year,
  SUM(p.policyCount) AS n_policies,
  SUM(CASE WHEN p.occupancyType IN (1,2,3) THEN p.policyCount ELSE 0 END) AS n_policies_res,
  SUM(p.totalInsurancePremiumOfThePolicy) AS premium,
  SUM(p.totalBuildingInsuranceCoverage) AS tiv_bldg,
  SUM(CASE WHEN p.occupancyType IN (1,2,3) THEN p.totalBuildingInsuranceCoverage ELSE 0 END) AS tiv_bldg_res,
  SUM(p.totalContentsInsuranceCoverage) AS tiv_cont
FROM read_parquet('{RAW}/NfipPoliciesV3.parquet') p
JOIN state_map sm ON p.propertyState = sm.state
WHERE year(p.policyEffectiveDate) BETWEEN 2009 AND 2024
  AND p.propertyState NOT IN ('AL','AK','AZ','AR','CA','CO','CT')
GROUP BY 1,2,3
""")
print("other-state county-year rows:", con.execute("SELECT COUNT(*) FROM pol_cy").fetchone()[0])
con.execute("INSERT INTO pol_cy SELECT * FROM pol_cy_fixed")
n = con.execute("SELECT COUNT(*) FROM pol_cy").fetchone()[0]
print(f"total county-year rows: {n:,}")
con.execute(f"COPY pol_cy TO '{INT}/policies_county_year.parquet' (FORMAT PARQUET)")
print("wrote policies_county_year.parquet")
print("DONE")
