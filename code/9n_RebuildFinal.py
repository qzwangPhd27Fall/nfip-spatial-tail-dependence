#!/usr/bin/env python3
"""
9n_RebuildFinal.py (v2) — aggregate pol_geo_fix (has full fields) + keep other states
"""
import duckdb

RAW = "/Volumes/UIBE-tran/NFIP_tail/data/raw"
INT = "/Volumes/UIBE-tran/NFIP_tail/data/intermediate"
con = duckdb.connect()

con.execute(f"""
CREATE OR REPLACE TABLE suf_map AS
SELECT state, RIGHT(censusGeoid,6) AS suf6, MAX(countyCode) AS cc
FROM read_parquet('{RAW}/NfipClaimsV3.parquet')
WHERE countyCode IS NOT NULL AND LENGTH(countyCode)=5 AND censusGeoid IS NOT NULL
GROUP BY 1,2
""")

con.execute(f"""
CREATE OR REPLACE TABLE pol_cy_fixed AS
SELECT
  COALESCE(pg.new_county, sm.cc) AS county_fips,
  LEFT(COALESCE(pg.new_county, sm.cc),2) AS state_fips,
  year(pg.policyEffectiveDate) AS year,
  SUM(pg.policyCount) AS n_policies,
  SUM(CASE WHEN pg.occupancyType IN (1,2,3) THEN pg.policyCount ELSE 0 END) AS n_policies_res,
  SUM(pg.premium) AS premium,
  SUM(pg.tivb) AS tiv_bldg,
  SUM(CASE WHEN pg.occupancyType IN (1,2,3) THEN pg.tivb ELSE 0 END) AS tiv_bldg_res,
  SUM(pg.tivc) AS tiv_cont
FROM read_parquet('{INT}/pol_geo_fix.parquet') pg
LEFT JOIN suf_map sm ON pg.propertyState = sm.state AND RIGHT(pg.censusGeoid,6) = sm.suf6
WHERE COALESCE(pg.new_county, sm.cc) IS NOT NULL
GROUP BY 1,2,3
""")
n = con.execute("SELECT COUNT(*) FROM pol_cy_fixed").fetchone()[0]
print(f"7-state fixed county-year rows: {n:,}")

con.execute(f"""
CREATE OR REPLACE TABLE pol_cy AS
SELECT * FROM read_parquet('{INT}/policies_county_year.parquet')
WHERE state_fips NOT IN ('01','02','04','05','06','08','09')
""")
other = con.execute("SELECT COUNT(*) FROM pol_cy").fetchone()[0]
print(f"other-state rows kept: {other:,}")
con.execute("INSERT INTO pol_cy SELECT * FROM pol_cy_fixed")
tot = con.execute("SELECT COUNT(*) FROM pol_cy").fetchone()[0]
print(f"total county-year rows: {tot:,}")
con.execute(f"COPY pol_cy TO '{INT}/policies_county_year.parquet' (FORMAT PARQUET)")
print("wrote policies_county_year.parquet")
print("DONE")
