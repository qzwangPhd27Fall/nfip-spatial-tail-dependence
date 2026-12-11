#!/usr/bin/env python3
"""
2a_MergePanel.py

Build master analysis panels:
  A. county_year panel (2009-2024): claims + exposure + loss ratios
  B. state_year panel (1990-2024): real-$ losses (dependence estimation)
     + state_year exposure/loss ratio (2009-2024)

Decisions:
- Loss ratio (LR) = paid_nominal / TIV_nominal same year (ratio needs no deflation)
- TIV = tiv_bldg + tiv_cont
- Units: county_fips (5-char string), year int
- LR defined only when TIV > 0; missing TIV -> LR NULL (not zero)

Inputs:
- data/intermediate/claims_county_year.parquet
- data/intermediate/policies_county_year.parquet
- data/raw/cpi_annual_2024index.csv
Outputs:
- data/clean/master_county_year.parquet
- data/clean/master_state_year.parquet
Date: 2026-12-11
"""
import duckdb

INT = "/Volumes/UIBE-tran/NFIP_tail/data/intermediate"
CLEAN = "/Volumes/UIBE-tran/NFIP_tail/data/clean"
RAW = "/Volumes/UIBE-tran/NFIP_tail/data/raw"
con = duckdb.connect()
con.execute("SET memory_limit='6GB'")

print("=== A. county-year master (2009-2024) ===")
con.execute(f"""
CREATE OR REPLACE TABLE mcy AS
SELECT
  p.county_fips,
  p.state_fips,
  p.year,
  COALESCE(c.n_claims, 0)        AS n_claims,
  COALESCE(c.n_paid_claims, 0)    AS n_paid_claims,
  COALESCE(c.paid_bldg, 0)        AS paid_bldg,
  COALESCE(c.paid_cont, 0)        AS paid_cont,
  COALESCE(c.paid_total, 0)       AS paid_total,
  COALESCE(c.paid_icc, 0)         AS paid_icc,
  p.n_policies,
  p.tiv_bldg,
  p.tiv_cont,
  p.tiv_bldg + p.tiv_cont         AS tiv_total,
  p.premium,
  p.n_policies_res,
  p.tiv_bldg_res
FROM read_parquet('{INT}/policies_county_year.parquet') p
LEFT JOIN read_parquet('{INT}/claims_county_year.parquet') c
  ON p.county_fips = c.county_fips AND p.year = c.year
""")
n = con.execute("SELECT COUNT(*) FROM mcy").fetchone()[0]
n_null = con.execute("SELECT COUNT(*) FROM mcy WHERE tiv_total IS NULL OR tiv_total = 0").fetchone()[0]
print(f"rows: {n:,} | TIV null/zero: {n_null:,}")

con.execute(f"""
CREATE OR REPLACE TABLE mcy2 AS
SELECT
  county_fips,
  state_fips,
  year,
  SUM(n_claims) AS n_claims,
  SUM(n_paid_claims) AS n_paid_claims,
  SUM(paid_bldg) AS paid_bldg,
  SUM(paid_cont) AS paid_cont,
  SUM(paid_total) AS paid_total,
  SUM(paid_icc) AS paid_icc,
  SUM(n_policies) AS n_policies,
  SUM(tiv_bldg) AS tiv_bldg,
  SUM(tiv_cont) AS tiv_cont,
  SUM(tiv_total) AS tiv_total,
  SUM(premium) AS premium,
  SUM(n_policies_res) AS n_policies_res,
  SUM(tiv_bldg_res) AS tiv_bldg_res
FROM mcy
GROUP BY 1,2,3
""")
con.execute(f"""
CREATE OR REPLACE TABLE mcy3 AS
SELECT *,
  CASE WHEN tiv_total > 0 THEN paid_total / tiv_total END AS loss_ratio,
  CASE WHEN tiv_total > 0 THEN (paid_bldg + paid_cont) / tiv_total END AS loss_ratio_pc
FROM mcy2
""")
n_dup = con.execute("SELECT COUNT(*) FROM (SELECT county_fips, state_fips, year, COUNT(*) c FROM mcy3 GROUP BY 1,2,3 HAVING c>1)").fetchone()[0]
assert n_dup == 0, f"dups: {n_dup}"
print("uniqueness OK (county, state, year)")
# resolve the 3 historically conflicted counties by keeping the state with larger TIV
con.execute("""
CREATE OR REPLACE TABLE mcy4 AS
SELECT * FROM mcy3
QUALIFY ROW_NUMBER() OVER (PARTITION BY county_fips, year ORDER BY tiv_total DESC) = 1
""")
print("conflicted-county rows resolved:", con.execute("SELECT COUNT(*) FROM mcy3").fetchone()[0],
      "->", con.execute("SELECT COUNT(*) FROM mcy4").fetchone()[0])

con.execute(f"COPY mcy4 TO '{CLEAN}/master_county_year.parquet' (FORMAT PARQUET)")
print(f"saved master_county_year.parquet ({n:,} rows)")

print("\n=== B. state-year (1990-2024, dependence series) ===")
con.execute(f"""
CREATE OR REPLACE TABLE msy AS
SELECT
  LEFT(c.county_fips,2) AS state_fips,
  c.year,
  SUM(c.n_claims) AS n_claims,
  SUM(c.paid_total) AS paid_nom,
  SUM(c.paid_total * d.deflator_2024) AS paid_real,
  SUM(c.n_paid_claims) AS n_paid_claims
FROM read_parquet('{INT}/claims_county_year.parquet') c
JOIN read_csv_auto('{RAW}/cpi_annual_2024index.csv') d ON c.year = d.year
GROUP BY 1, 2
""")
n = con.execute("SELECT COUNT(*) FROM msy").fetchone()[0]
print(f"state-year rows (1990-2024): {n:,}")

# join exposure 2009-2024
con.execute(f"""
CREATE OR REPLACE TABLE msy2 AS
SELECT
  s.*,
  p.n_policies, p.tiv_bldg, p.tiv_cont, p.tiv_bldg + p.tiv_cont AS tiv_total, p.premium,
  CASE WHEN p.tiv_bldg + p.tiv_cont > 0 THEN s.paid_nom / (p.tiv_bldg + p.tiv_cont) END AS loss_ratio
FROM msy s
LEFT JOIN (
  SELECT state_fips, year,
         SUM(n_policies) n_policies, SUM(tiv_bldg) tiv_bldg, SUM(tiv_cont) tiv_cont,
         SUM(premium) premium
  FROM read_parquet('{INT}/policies_county_year.parquet')
  GROUP BY 1,2
) p ON s.state_fips = p.state_fips AND s.year = p.year
""")
con.execute(f"COPY msy2 TO '{CLEAN}/master_state_year.parquet' (FORMAT PARQUET)")
print(f"saved master_state_year.parquet ({n:,} rows)")

print("\n=== sanity: state-year top losses ===")
for r in con.execute("""
SELECT year, state_fips, ROUND(paid_real/1e9,2) p
FROM msy2 ORDER BY paid_real DESC LIMIT 8
""").fetchall():
    print(f"  {r[0]} {r[1]}: ${r[2]}B (2024$)")

print("\n=== sanity: national loss ratio 2009-2024 ===")
for r in con.execute("""
SELECT year, ROUND(SUM(paid_nom)/1e9,2) paid_bn,
       ROUND(SUM(tiv_total)/1e9,0) tiv_bn,
       ROUND(SUM(paid_nom)/SUM(tiv_total)*1000,2) lr_per_mille
FROM msy2 WHERE year BETWEEN 2009 AND 2024 GROUP BY 1 ORDER BY 1
""").fetchall():
    print(f"  {r[0]}: paid ${r[1]}B | TIV ${r[2]}B | LR {r[3]}‰")

print("\nDONE")
