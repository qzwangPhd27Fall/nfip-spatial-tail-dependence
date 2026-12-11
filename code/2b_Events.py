#!/usr/bin/env python3
"""
2b_Events.py

Build event-level structure from NFIP claims:
- floodEvent coverage and semantics
- event table: year, event, n_claims, n_counties, n_states, paid_total
- multi-state event share (hypercluster evidence)
- event frequency by year

Inputs:
- data/raw/NfipClaimsV3.parquet
Outputs:
- data/intermediate/events.parquet  (event-level aggregates)
- printed diagnostics
Date: 2026-12-11
"""
import duckdb

RAW = "/Volumes/UIBE-tran/NFIP_tail/data/raw"
INT = "/Volumes/UIBE-tran/NFIP_tail/data/intermediate"
con = duckdb.connect()
con.execute("SET memory_limit='6GB'")

print("=== floodEvent semantics ===")
for r in con.execute(f"""
SELECT floodEvent, COUNT(*) n
FROM read_parquet('{RAW}/NfipClaimsV3.parquet')
WHERE floodEvent IS NOT NULL AND yearOfLoss >= 1990 AND yearOfLoss <= 2024
GROUP BY 1 ORDER BY 2 DESC LIMIT 8
""").fetchall():
    print(f"  {r[0]!r}: {r[1]:,}")

print("\n=== floodEvent length distribution ===")
for r in con.execute(f"""
SELECT length(floodEvent) len, COUNT(*) n
FROM read_parquet('{RAW}/NfipClaimsV3.parquet')
WHERE floodEvent IS NOT NULL AND yearOfLoss >= 1990
GROUP BY 1 ORDER BY 2 DESC LIMIT 6
""").fetchall():
    print(f"  len {r[0]}: {r[1]:,}")

print("\n=== build event table (1990-2024) ===")
con.execute(f"""
CREATE OR REPLACE TABLE events AS
SELECT
  floodEvent AS event,
  yearOfLoss AS year,
  COUNT(*) AS n_claims,
  COUNT(DISTINCT LPAD(CAST(countyCode AS VARCHAR),5,'0')) AS n_counties,
  COUNT(DISTINCT state) AS n_states,
  SUM(COALESCE(amountPaidOnBuildingClaim,0)+COALESCE(amountPaidOnContentsClaim,0)) AS paid_nom
FROM read_parquet('{RAW}/NfipClaimsV3.parquet')
WHERE floodEvent IS NOT NULL
  AND yearOfLoss >= 1990 AND yearOfLoss <= 2024
  AND countyCode IS NOT NULL
GROUP BY 1, 2
""")
n_ev = con.execute("SELECT COUNT(*) FROM events").fetchone()[0]
print(f"distinct events: {n_ev:,}")

print("\n=== event size distribution ===")
r = con.execute("""
SELECT
  SUM(CASE WHEN n_states = 1 THEN 1 ELSE 0 END) AS single_state,
  SUM(CASE WHEN n_states = 2 THEN 1 ELSE 0 END) AS two_state,
  SUM(CASE WHEN n_states >= 3 THEN 1 ELSE 0 END) AS multi_state
FROM events
""").fetchone()
print(f"single-state events: {r[0]:,} | two-state: {r[1]:,} | 3+ state: {r[2]:,}")

print("\n=== paid by event span (multi-state share of losses) ===")
for r in con.execute("""
SELECT
  CASE WHEN n_states=1 THEN '1' WHEN n_states=2 THEN '2' ELSE '3+' END AS span,
  SUM(paid_nom)::DOUBLE AS paid, COUNT(*) AS n
FROM events GROUP BY 1 ORDER BY 2 DESC
""").fetchall():
    print(f"  {r[0]} state(s): ${r[1]/1e9:.2f}B paid | {r[2]:,} events")

print("\n=== top 12 events by paid ===")
for r in con.execute("""
SELECT year, event, n_states, n_counties, ROUND(paid_nom/1e9,2) p
FROM events ORDER BY paid_nom DESC LIMIT 12
""").fetchall():
    print(f"  {r[0]} | {r[1]!r} | {r[2]} states | {r[3]} counties | ${r[4]}B")

print("\n=== events per year (1990-2024) ===")
for r in con.execute("""
SELECT year, COUNT(*) n_events, ROUND(SUM(paid_nom)/1e9,2) paid_bn
FROM events GROUP BY 1 ORDER BY 1
""").fetchall():
    print(f"  {r[0]}: {r[1]:,} events | ${r[2]}B")

con.execute(f"COPY events TO '{INT}/events.parquet' (FORMAT PARQUET)")
print(f"\nsaved events.parquet ({n_ev:,} rows)")

print("\n=== floodEvent coverage by year (for gap analysis) ===")
for r in con.execute(f"""
SELECT yearOfLoss y,
       COUNT(*) tot,
       COUNT(*) FILTER (WHERE floodEvent IS NOT NULL) has_ev
FROM read_parquet('{RAW}/NfipClaimsV3.parquet')
WHERE yearOfLoss BETWEEN 1990 AND 2024
GROUP BY 1 ORDER BY 1
""").fetchall():
    print(f"  {r[0]}: {r[2]:,}/{r[1]:,} ({r[2]/r[1]*100:.0f}%)")

print("\nDONE")
