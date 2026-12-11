#!/usr/bin/env python3
"""
1c_CleanPolicies.py  (v2 — geoid 倒序缺陷修复版; 暂存, 盘恢复后放回 NFIP_tail/code/)

v3 数据缺陷(已验证): 单数字州FIPS(01-09)在 censusGeoid 中倒序存储
(AL=01->'10', AK=02->'20', AZ=04->'40', AR=05->'50', CA=06->'60',
 CO=08->'80', CT=09->'90'); 两位数州码正常。
修复: 州码以 propertyState 经 claims 州名映射为准;
      县码 = SUBSTR(censusGeoid,3,3); county_fips = state_fips || 县码。
验证样本: AL '10030107032' -> 01+'030' ✓ | GA '130210134101' -> 13+'021' ✓
          CA '60014001001' -> 06+'014' ✓ | CO '80050067051' -> 08+'005' ✓
"""
import duckdb

RAW = "/Volumes/UIBE-tran/NFIP_tail/data/raw"
INT = "/Volumes/UIBE-tran/NFIP_tail/data/intermediate"
con = duckdb.connect()
con.execute("SET memory_limit='6GB'")

print("=== build state abbreviation -> FIPS map from claims ===")
con.execute(f"""
CREATE OR REPLACE TABLE state_map AS
SELECT DISTINCT state, LEFT(county_fips,2) AS state_fips
FROM read_parquet('{INT}/claims_county_year.parquet')
""")
n_sm = con.execute("SELECT COUNT(*) FROM state_map").fetchone()[0]
print(f"state map rows: {n_sm}")

print("=== aggregate county-year exposure (2009-2024) ===")
con.execute(f"""
CREATE OR REPLACE TABLE pol_cy AS
SELECT
  sm.state_fips || SUBSTR(p.censusGeoid,3,3) AS county_fips,
  sm.state_fips,
  year(p.policyEffectiveDate) AS year,
  SUM(p.policyCount) AS n_policies,
  SUM(p.totalBuildingInsuranceCoverage) AS tiv_bldg,
  SUM(p.totalContentsInsuranceCoverage) AS tiv_cont,
  SUM(CASE WHEN p.totalInsurancePremiumOfThePolicy >= 0
           THEN p.totalInsurancePremiumOfThePolicy ELSE 0 END) AS premium,
  SUM(CASE WHEN p.occupancyType IN (1,2,3,11,12,13) THEN p.policyCount ELSE 0 END) AS n_policies_res,
  SUM(CASE WHEN p.occupancyType IN (1,2,3,11,12,13)
           THEN p.totalBuildingInsuranceCoverage ELSE 0 END) AS tiv_bldg_res
FROM read_parquet('{RAW}/NfipPoliciesV3.parquet') p
JOIN state_map sm ON p.propertyState = sm.state
WHERE p.censusGeoid IS NOT NULL
  AND year(p.policyEffectiveDate) BETWEEN 2009 AND 2024
GROUP BY 1,2,3
""")
n = con.execute("SELECT COUNT(*) FROM pol_cy").fetchone()[0]
print(f"county-year rows: {n:,}")

n_dup = con.execute("SELECT COUNT(*) FROM (SELECT county_fips, year, COUNT(*) c FROM pol_cy GROUP BY 1,2 HAVING c>1)").fetchone()[0]
assert n_dup == 0, f"duplicates: {n_dup}"
print("uniqueness (county_fips, year): OK")

s = con.execute("""
SELECT COUNT(DISTINCT county_fips), COUNT(DISTINCT state_fips),
       MIN(year), MAX(year), SUM(n_policies)
FROM pol_cy
""").fetchone()
print(f"counties: {s[0]:,} | states: {s[1]} | years: {s[2]}-{s[3]} | policies: {s[4]:,}")
assert s[1] == 51, f"expected 51 states, got {s[1]}"

con.execute(f"COPY pol_cy TO '{INT}/policies_county_year.parquet' (FORMAT PARQUET)")
print("saved -> policies_county_year.parquet")
print("\nDONE")
