#!/usr/bin/env python3
"""
9f_FixPoliciesCounty.py — rebuild policies_county_year with correct county FIPS

Root cause: for the 7 single-digit-FIPS states (AL AK AZ AR CA CO CT) the
policies v3 censusGeoid stores the state prefix reversed AND the county-digit
segment reversed.  The prior derivation (state via propertyState, county =
SUBSTR(geoid,3,3)) left the county digits reversed for these 7 states
(e.g. CA 06054 Monterey -> "06450"; AZ 04092 -> "04239").

Fix: county_digits = REVERSE(SUBSTR(geoid,3,3)) for the 7 single-digit states,
else SUBSTR(geoid,3,3) as-is.  Rebuilds data/intermediate/policies_county_year.parquet.
"""
import duckdb

RAW = "/Volumes/UIBE-tran/NFIP_tail/data/raw"
INT = "/Volumes/UIBE-tran/NFIP_tail/data/intermediate"
SINGLE = ("01", "02", "04", "05", "06", "08", "09")

con = duckdb.connect()

con.execute(f"""
CREATE OR REPLACE TABLE state_map AS
SELECT DISTINCT state, LEFT(county_fips,2) AS state_fips
FROM read_parquet('{INT}/claims_county_year.parquet')
""")
print("state_map:", con.execute("SELECT COUNT(*) FROM state_map").fetchone()[0])

con.execute(f"""
CREATE OR REPLACE TABLE pol_cy AS
SELECT
  sm.state_fips || CASE
    WHEN sm.state_fips IN {SINGLE} THEN REVERSE(SUBSTR(p.censusGeoid,3,3))
    ELSE SUBSTR(p.censusGeoid,3,3)
  END AS county_fips,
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
GROUP BY 1, 2, 3
""")
n = con.execute("SELECT COUNT(*) FROM pol_cy").fetchone()[0]
print(f"county-year rows: {n:,}")

# verify CA sample now valid
print("CA sample after fix:")
print(con.execute("""
SELECT DISTINCT county_fips FROM pol_cy WHERE county_fips LIKE '06%' LIMIT 8
""").fetchdf().to_string())
print("AZ sample after fix:")
print(con.execute("""
SELECT DISTINCT county_fips FROM pol_cy WHERE county_fips LIKE '04%' LIMIT 8
""").fetchdf().to_string())

con.execute(f"COPY pol_cy TO '{INT}/policies_county_year.parquet' (FORMAT PARQUET)")
print("wrote policies_county_year.parquet")
print("DONE")
