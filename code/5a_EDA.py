#!/usr/bin/env python3
"""
5a_EDA.py (stats-only; figures moved to 5b_Figures.py pending matplotlib fix)

EDA on claims county-year panel: annual series, zero-inflation,
concentration, extreme-event sanity, event-field coverage.

Inputs:
- data/intermediate/claims_county_year.parquet
- data/raw/cpi_annual_2024index.csv
Outputs: printed statistics (no files)
Date: 2026-12-11
"""
import duckdb

INT = "/Volumes/UIBE-tran/NFIP_tail/data/intermediate"
RAW = "/Volumes/UIBE-tran/NFIP_tail/data/raw"
con = duckdb.connect()

print("=" * 70)
print("1. Annual series (national)")
print("=" * 70)
con.execute(f"""
CREATE OR REPLACE TABLE cy AS
SELECT c.*, d.deflator_2024,
       c.paid_total * d.deflator_2024 AS paid_total_real
FROM read_parquet('{INT}/claims_county_year.parquet') c
JOIN read_csv_auto('{RAW}/cpi_annual_2024index.csv') d ON c.year = d.year
""")
n = con.execute("SELECT COUNT(*) FROM cy").fetchone()[0]
print(f"panel rows after CPI join: {n:,}")

ann = con.execute("""
SELECT year,
       SUM(paid_total)/1e9 AS paid_nom_B,
       SUM(paid_total_real)/1e9 AS paid_real_B,
       SUM(n_claims) AS n_claims,
       SUM(CASE WHEN paid_total > 0 THEN 1 ELSE 0 END) AS n_pos_cy,
       COUNT(*) AS n_cy
FROM cy GROUP BY year ORDER BY year
""").fetchall()
print(f"{'year':>5} {'paid_nom_B':>11} {'paid_real_B':>11} {'claims':>9} {'pos_cy':>6} {'tot_cy':>6}")
for r in ann:
    print(f"{r[0]:>5} {r[1]:>11.2f} {r[2]:>11.2f} {r[3]:>9,} {r[4]:>6,} {r[5]:>6,}")

print("\n" + "=" * 70)
print("2. Zero-inflation & loss distribution (real)")
print("=" * 70)
z = con.execute("""
SELECT
  ROUND(SUM(CASE WHEN paid_total = 0 THEN 1.0 ELSE 0 END)/COUNT(*),4) AS zero_share,
  AVG(paid_total_real) AS mean_paid,
  MEDIAN(paid_total_real) AS med_paid,
  MAX(paid_total_real) AS max_paid,
  QUANTILE_CONT(paid_total_real, 0.99) AS q99,
  QUANTILE_CONT(paid_total_real, 0.999) AS q999
FROM cy
""").fetchone()
print(f"zero-paid share of county-years: {z[0]*100:.1f}%")
print(f"mean ${z[1]:,.0f} | median ${z[2]:,.0f} | q99 ${z[4]:,.0f} | q99.9 ${z[5]:,.0f} | max ${z[3]:,.0f}")

print("\n" + "=" * 70)
print("3. Concentration")
print("=" * 70)
nat = con.execute("SELECT SUM(paid_total_real) FROM cy").fetchone()[0]
top5 = con.execute("""
SELECT county_fips, state, SUM(paid_total_real) p FROM cy
GROUP BY 1,2 ORDER BY p DESC LIMIT 5
""").fetchall()
print("top 5 counties (1990-2024, 2024$):")
for f, s, p in top5:
    print(f"  {f} {s}: ${p/1e9:.2f}B ({p/nat*100:.1f}% of national)")

def topk_share(k):
    return con.execute(f"""
        SELECT SUM(p) FROM (
          SELECT county_fips, SUM(paid_total_real) p FROM cy GROUP BY 1 ORDER BY p DESC LIMIT {k}
        )
    """).fetchone()[0] / nat * 100
print(f"top10 counties share: {topk_share(10):.1f}% | top50: {topk_share(50):.1f}% | top100: {topk_share(100):.1f}%")

print("\n" + "=" * 70)
print("4. Extreme county-year sanity check (known disasters)")
print("=" * 70)
for r in con.execute("""
SELECT year, county_fips, state, ROUND(paid_total_real/1e9,2) p
FROM cy ORDER BY paid_total_real DESC LIMIT 12
""").fetchall():
    print(f"  {r[0]} {r[1]} {r[2]}: ${r[3]}B")

print("\n" + "=" * 70)
print("5. Event-field coverage (hypercluster feasibility)")
print("=" * 70)
ev = con.execute(f"""
SELECT
  COUNT(*) FILTER (WHERE floodEvent IS NOT NULL),
  COUNT(*) FILTER (WHERE eventDesignationNumber IS NOT NULL),
  COUNT(*)
FROM read_parquet('{RAW}/NfipClaimsV3.parquet')
WHERE yearOfLoss >= 1990 AND yearOfLoss <= 2024
""").fetchone()
print(f"floodEvent: {ev[0]:,}/{ev[2]:,} ({ev[0]/ev[2]*100:.1f}%) | eventDesignation: {ev[1]:,}/{ev[2]:,} ({ev[1]/ev[2]*100:.1f}%)")
evy = con.execute(f"""
SELECT yearOfLoss y, COUNT(*) FILTER (WHERE eventDesignationNumber IS NOT NULL) n
FROM read_parquet('{RAW}/NfipClaimsV3.parquet')
WHERE yearOfLoss >= 1990 AND yearOfLoss <= 2024
GROUP BY 1 ORDER BY 1
""").fetchall()
print("designation coverage by year:")
for y, nn in evy:
    if y <= 1995 or y >= 2020:
        print(f"  {y}: {nn:,}")

print("\nDONE")
