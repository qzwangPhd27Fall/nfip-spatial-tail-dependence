#!/usr/bin/env python3
"""
3b_EventCatalog.py

Build simulation-ready event catalog (duckdb only, no numpy needed):
- event_state_paid: (event, year, state) -> paid_nom, paid_real
- event master: frequency stats, span, total paid_real
- background losses: claims without floodEvent -> state-year paid_real

Inputs:
- data/raw/NfipClaimsV3.parquet
- data/raw/cpi_annual_2024index.csv
Outputs:
- data/intermediate/event_state_paid.parquet
- data/intermediate/event_master.parquet
- data/intermediate/background_state_year.parquet
Date: 2026-12-11
"""
import duckdb

RAW = "/Volumes/UIBE-tran/NFIP_tail/data/raw"
INT = "/Volumes/UIBE-tran/NFIP_tail/data/intermediate"
con = duckdb.connect()
con.execute("SET memory_limit='6GB'")

print("=== event-state paid matrix ===")
con.execute(f"""
CREATE OR REPLACE TABLE ev_state AS
SELECT
  floodEvent AS event,
  yearOfLoss AS year,
  state,
  SUM(COALESCE(amountPaidOnBuildingClaim,0)+COALESCE(amountPaidOnContentsClaim,0)) AS paid_nom
FROM read_parquet('{RAW}/NfipClaimsV3.parquet')
WHERE floodEvent IS NOT NULL
  AND yearOfLoss BETWEEN 1990 AND 2024
  AND state IS NOT NULL AND state <> ''
  AND countyCode IS NOT NULL
GROUP BY 1,2,3
""")
n = con.execute("SELECT COUNT(*) FROM ev_state").fetchone()[0]
print(f"event-state rows: {n:,}")

# deflate
con.execute(f"""
CREATE OR REPLACE TABLE ev_state_r AS
SELECT e.*, e.paid_nom * d.deflator_2024 AS paid_real
FROM ev_state e
JOIN read_csv_auto('{RAW}/cpi_annual_2024index.csv') d ON e.year = d.year
""")
con.execute(f"COPY ev_state_r TO '{INT}/event_state_paid.parquet' (FORMAT PARQUET)")

print("\n=== event master ===")
con.execute(f"""
CREATE OR REPLACE TABLE ev_master AS
SELECT
  event, year,
  COUNT(DISTINCT state) AS n_states,
  SUM(paid_real) AS paid_real,
  ROUND(SUM(paid_real)/1e9,3) AS paid_real_bn
FROM ev_state_r
GROUP BY 1,2
""")
con.execute(f"COPY ev_master TO '{INT}/event_master.parquet' (FORMAT PARQUET)")

print("=== event frequency stats ===")
fr = con.execute("""
SELECT year, COUNT(*) n FROM ev_master GROUP BY 1
""").fetchall()
import statistics
counts = [r[1] for r in fr]
print(f"years: {len(fr)} | events total: {sum(counts)} | mean/yr: {statistics.mean(counts):.2f} | var/yr: {statistics.variance(counts):.2f} | max: {max(counts)}")
print(f"overdispersion ratio var/mean: {statistics.variance(counts)/statistics.mean(counts):.2f}")

print("\n=== top 10 events by real paid ===")
for r in con.execute("""
SELECT year, event, n_states, paid_real_bn FROM ev_master
ORDER BY paid_real_bn DESC LIMIT 10
""").fetchall():
    print(f"  {r[0]} {r[1]!r}: {r[2]} states | ${r[3]}B")

print("\n=== background (no floodEvent) state-year ===")
con.execute(f"""
CREATE OR REPLACE TABLE bg AS
SELECT
  state, yearOfLoss AS year,
  SUM(COALESCE(amountPaidOnBuildingClaim,0)+COALESCE(amountPaidOnContentsClaim,0)) AS paid_nom
FROM read_parquet('{RAW}/NfipClaimsV3.parquet')
WHERE (floodEvent IS NULL OR floodEvent = 'Flooding')
  AND yearOfLoss BETWEEN 1990 AND 2024
  AND state IS NOT NULL AND state <> ''
  AND countyCode IS NOT NULL
GROUP BY 1,2
""")
con.execute(f"""
CREATE OR REPLACE TABLE bg_r AS
SELECT b.*, b.paid_nom * d.deflator_2024 AS paid_real
FROM bg b
JOIN read_csv_auto('{RAW}/cpi_annual_2024index.csv') d ON b.year = d.year
""")
nbg = con.execute("SELECT COUNT(*) FROM bg_r").fetchone()[0]
tot = con.execute("SELECT SUM(paid_real)/1e9 FROM bg_r").fetchone()[0]
con.execute(f"COPY bg_r TO '{INT}/background_state_year.parquet' (FORMAT PARQUET)")
print(f"background state-year rows: {nbg:,} | total ${tot:.1f}B (2024$)")

print("\nDONE")
