#!/usr/bin/env python3
"""
2c_SVI.py

Process SVI 2020 county data + equity metrics for Fig 4:
- county RPL_THEMES (overall SVI percentile)
- state-level: share of TIV in high-SVI counties (RPL_THEMES >= 0.9)
- county loss-ratio by SVI quartile (2009-2024)
- premium burden by SVI quartile

Inputs:
- data/raw/svi2020_us_county.csv
- data/clean/master_county_year.parquet
Outputs:
- data/intermediate/svi_county.parquet
- data/intermediate/equity_stats.json
Date: 2026-12-11
"""
import json
import duckdb
import numpy as np

RAW = "/Volumes/UIBE-tran/NFIP_tail/data/raw"
INT = "/Volumes/UIBE-tran/NFIP_tail/data/intermediate"
CLEAN = "/Volumes/UIBE-tran/NFIP_tail/data/clean"
RES = "/Volumes/UIBE-tran/NFIP_tail/results/tables"
con = duckdb.connect()

con.execute(f"""
CREATE OR REPLACE TABLE svi AS
SELECT
  LPAD(CAST(FIPS AS VARCHAR),5,'0') AS county_fips,
  CAST(RPL_THEMES AS DOUBLE) AS svi_pct,
  CAST(E_TOTPOP AS BIGINT) AS pop,
  CAST(E_POV150 AS BIGINT) AS n_pov150,
  CAST(E_UNEMP AS BIGINT) AS n_unemp
FROM read_csv_auto('{RAW}/svi2020_us_county.csv', header=true)
WHERE FIPS IS NOT NULL AND FIPS != 0
""")
n = con.execute("SELECT COUNT(*) FROM svi").fetchone()[0]
print(f"svi counties: {n:,}")

con.execute(f"COPY svi TO '{INT}/svi_county.parquet' (FORMAT PARQUET)")

# ---- equity stats ----
# county-level: TIV 2024, paid 2009-2024, premium 2024
con.execute(f"""
CREATE OR REPLACE TABLE eq AS
SELECT
  m.county_fips,
  s.svi_pct,
  m.tiv_total AS tiv_2024,
  m.n_policies,
  m.premium AS premium_2024
FROM read_parquet('{CLEAN}/master_county_year.parquet') m
JOIN svi s ON m.county_fips = s.county_fips
WHERE m.year = 2024
""")
n_eq = con.execute("SELECT COUNT(*) FROM eq").fetchone()[0]
print(f"equity join rows: {n_eq:,}")

stats = {}
stats["counties_joined"] = n_eq
for q, lo, hi in [("low", 0, 0.25), ("mid-low", 0.25, 0.5), ("mid-high", 0.5, 0.75), ("high", 0.75, 1.01)]:
    r = con.execute(f"""
    SELECT COUNT(*), SUM(tiv_2024), SUM(premium_2024)
    FROM eq WHERE svi_pct >= {lo} AND svi_pct < {hi}
    """).fetchone()
    stats[q] = dict(n_counties=r[0], tiv_bn=round(r[1]/1e9, 1), premium_bn=round(r[2]/1e9, 1))
    print(f"  SVI {q}: {r[0]} counties | TIV ${r[1]/1e9:.0f}B | premium ${r[2]/1e9:.1f}B")

# high-SVI share of TIV by state
con.execute(f"""
CREATE OR REPLACE TABLE st_svi AS
SELECT
  LEFT(m.county_fips,2) AS state_fips,
  SUM(CASE WHEN s.svi_pct >= 0.9 THEN m.tiv_total ELSE 0 END) AS tiv_high_svi,
  SUM(m.tiv_total) AS tiv_total
FROM read_parquet('{CLEAN}/master_county_year.parquet') m
JOIN svi s ON m.county_fips = s.county_fips
WHERE m.year = 2024
GROUP BY 1
""")
share = con.execute("""
SELECT state_fips, tiv_high_svi / tiv_total AS high_svi_share FROM st_svi ORDER BY 2 DESC
""").fetchall()
print("\nstates with largest high-SVI TIV share:")
for r in share[:8]:
    print(f"  {r[0]}: {r[1]*100:.1f}%")

# loss ratios by SVI quartile (2009-2024 pooled)
con.execute(f"""
CREATE OR REPLACE TABLE lr AS
SELECT
  CASE WHEN s.svi_pct < 0.25 THEN 1 WHEN s.svi_pct < 0.5 THEN 2
       WHEN s.svi_pct < 0.75 THEN 3 ELSE 4 END AS q,
  m.paid_total, m.tiv_total
FROM read_parquet('{CLEAN}/master_county_year.parquet') m
JOIN svi s ON m.county_fips = s.county_fips
WHERE m.tiv_total > 0
""")
print("\nloss ratio (per mille) by SVI quartile, 2009-2024:")
for q in range(1, 5):
    r = con.execute(f"SELECT SUM(paid_total)/SUM(tiv_total)*1000 FROM lr WHERE q={q}").fetchone()[0]
    print(f"  Q{q}: {r:.2f}‰")

out = dict(
    svi_counties=n,
    quartiles=stats,
    loss_ratio_by_quartile={
        q: float(con.execute(f"SELECT SUM(paid_total)/SUM(tiv_total)*1000 FROM lr WHERE q={q}").fetchone()[0])
        for q in range(1, 5)
    },
    top_high_svi_states=[(r[0], float(r[1])) for r in share[:8]],
)
with open(f"{RES}/equity_stats.json", "w") as f:
    json.dump(out, f, indent=2)
print(f"\nsaved {RES}/equity_stats.json")
print("DONE")
