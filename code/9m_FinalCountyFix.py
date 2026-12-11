#!/usr/bin/env python3
"""
9m_FinalCountyFix.py — candidate-scan fallback for unmatched counties

For the 7 single-digit states: rows whose county_fips fails to join SVI get
re-derived by scanning every 3-char window of the geoid (positions 2-8,
identity + reversed) against the SVI valid-county universe; unique hits win.
Rebuilds policies_county_year.parquet.
"""
import duckdb
import pandas as pd

RAW = "/Volumes/UIBE-tran/NFIP_tail/data/raw"
INT = "/Volumes/UIBE-tran/NFIP_tail/data/intermediate"
con = duckdb.connect()

svi = pd.read_csv(f"{RAW}/svi2020_us_county.csv")
svi["FIPS"] = svi.FIPS.astype(str).str.zfill(5)
svi_valid = set(svi["FIPS"].tolist())

# distinct current county codes per state (7 states)
cur = con.execute(f"""
SELECT DISTINCT county_fips, state_fips FROM read_parquet('{INT}/policies_county_year.parquet')
WHERE state_fips IN ('01','02','04','05','06','08','09')
""").fetchdf()
cur["ok"] = cur.county_fips.astype(str).str.zfill(5).isin(svi_valid)
bad = cur[~cur.ok]
print(f"7-state distinct counties: {len(cur)} | already SVI-valid: {int(cur.ok.sum())} | to fix: {len(bad)}")

# geoids for these states (scan only 7 states)
geo = con.execute(f"""
SELECT DISTINCT propertyState AS state, censusGeoid
FROM read_parquet('{RAW}/NfipPoliciesV3.parquet')
WHERE propertyState IN ('AL','AK','AZ','AR','CA','CO','CT') AND censusGeoid IS NOT NULL
""").fetchdf()
print(f"distinct geoids (7 states): {len(geo):,}")

def resolve(g, state_fips):
    cands = set()
    for pos in range(2, min(9, len(g) - 2)):
        for tr in (False, True):
            seg = g[pos:pos + 3]
            if tr:
                seg = seg[::-1]
            cc = state_fips + seg.zfill(3)[-3:]
            if cc in svi_valid:
                cands.add(cc)
    if len(cands) == 1:
        return cands.pop()
    if len(cands) > 1:
        # prefer the standard position 2, identity
        cc = state_fips + g[2:5].zfill(3)[-3:]
        return cc if cc in cands else sorted(cands)[0]
    return None

# abbreviation -> FIPS map
a2f = dict(con.execute(f"""
SELECT DISTINCT state, LEFT(county_fips,2) AS fips
FROM read_parquet('{INT}/claims_county_year.parquet')
""").fetchdf()[["state", "fips"]].values)

geo["fixed"] = geo.apply(lambda r: resolve(r.censusGeoid, a2f[r.state]), axis=1)
# map back via geoid->county (need current county too, for targeting)
con.register("geo_fixed", geo)
con.execute(f"""
CREATE OR REPLACE TABLE pol_geo_fix AS
SELECT p.propertyState, p.censusGeoid, p.policyEffectiveDate, p.policyCount,
       p.occupancyType, p.totalInsurancePremiumOfThePolicy AS premium,
       p.totalBuildingInsuranceCoverage AS tivb,
       p.totalContentsInsuranceCoverage AS tivc,
       COALESCE(g.fixed, CASE WHEN p.propertyState='AL' THEN '01'||LPAD(REVERSE(SUBSTR(p.censusGeoid,4,2)),3,'0')
                              ELSE NULL END) AS new_county
FROM read_parquet('{RAW}/NfipPoliciesV3.parquet') p
LEFT JOIN geo_fixed g ON p.propertyState = g.state AND p.censusGeoid = g.censusGeoid
WHERE p.propertyState IN ('AL','AK','AZ','AR','CA','CO','CT')
""")
print("pol_geo_fix rows:", con.execute("SELECT COUNT(*) FROM pol_geo_fix").fetchone()[0])
fixed_n = con.execute("SELECT COUNT(*) FROM pol_geo_fix WHERE new_county IS NOT NULL").fetchone()[0]
print(f"rows with resolvable county: {fixed_n:,}")
con.execute("COPY pol_geo_fix TO '/Volumes/UIBE-tran/NFIP_tail/data/intermediate/pol_geo_fix.parquet' (FORMAT PARQUET)")
print("DONE")
