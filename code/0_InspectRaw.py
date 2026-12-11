#!/usr/bin/env python3
"""
0_InspectRaw.py

Inspect raw NFIP v3 parquet files: schema, row counts, key field coverage.
NO transformation here - read-only inspection.

Input:
- data/raw/NfipClaimsV3.parquet
- data/raw/NfipPoliciesV3.parquet

Output: printed schema + summary stats (no files written)

Date: 2026-12-11
"""
import duckdb

RAW = "/Volumes/UIBE-tran/NFIP_tail/data/raw"
con = duckdb.connect()

print("=" * 70)
print("NFIP CLAIMS V3")
print("=" * 70)
cols = con.execute(f"""
    DESCRIBE SELECT * FROM read_parquet('{RAW}/NfipClaimsV3.parquet')
""").fetchall()
print(f"Total columns: {len(cols)}")
for row in cols:
    name, dtype = row[0], row[1]
    print(f"  {name}  [{dtype}]")

print("\n--- row count ---")
n = con.execute(f"SELECT COUNT(*) FROM read_parquet('{RAW}/NfipClaimsV3.parquet')").fetchone()[0]
print(f"claims rows: {n:,}")

print("\n--- key field coverage ---")
agg = con.execute(f"""
    SELECT
      COUNT(DISTINCT countyCode) AS n_counties,
      COUNT(DISTINCT state) AS n_states,
      MIN(dateOfLoss) AS min_loss_date,
      MAX(dateOfLoss) AS max_loss_date,
      COUNT(*) FILTER (WHERE countyCode IS NULL) AS null_county,
      COUNT(*) FILTER (WHERE amountPaidOnBuildingClaim IS NULL) AS null_bldg_paid,
      COUNT(*) FILTER (WHERE amountPaidOnContentsClaim IS NULL) AS null_cont_paid
    FROM read_parquet('{RAW}/NfipClaimsV3.parquet')
""").fetchone()
print(f"distinct countyCode: {agg[0]:,}")
print(f"distinct state: {agg[1]:,}")
print(f"dateOfLoss range: {agg[2]} .. {agg[3]}")
print(f"null countyCode: {agg[4]:,}")
print(f"null amountPaidOnBuildingClaim: {agg[5]:,}")
print(f"null amountPaidOnContentsClaim: {agg[6]:,}")

print("\n--- annual claims count (top 8 + tail 5) ---")
try:
    yearly = con.execute(f"""
        SELECT year(CAST(dateOfLoss AS DATE)) AS y, COUNT(*) AS n
        FROM read_parquet('{RAW}/NfipClaimsV3.parquet')
        GROUP BY y ORDER BY y
    """).fetchall()
    for y, c in yearly[:8]:
        print(f"  {y}: {c:,}")
    print("  ...")
    for y, c in yearly[-5:]:
        print(f"  {y}: {c:,}")
except Exception as e:
    print(f"  year extraction failed: {e}")

print("\n" + "=" * 70)
print("NFIP POLICIES V3")
print("=" * 70)
pcols = con.execute(f"""
    DESCRIBE SELECT * FROM read_parquet('{RAW}/NfipPoliciesV3.parquet')
""").fetchall()
print(f"Total columns: {len(pcols)}")
for row in pcols:
    name, dtype = row[0], row[1]
    print(f"  {name}  [{dtype}]")

pn = con.execute(f"SELECT COUNT(*) FROM read_parquet('{RAW}/NfipPoliciesV3.parquet')").fetchone()[0]
print(f"\npolicies rows: {pn:,}")

print("\n--- policies key coverage ---")
pagg = con.execute(f"""
    SELECT
      COUNT(DISTINCT countyCode) AS n_counties,
      COUNT(DISTINCT state) AS n_states,
      MIN(policyEffectiveDate) AS min_eff,
      MAX(policyEffectiveDate) AS max_eff,
      COUNT(*) FILTER (WHERE countyCode IS NULL) AS null_county
    FROM read_parquet('{RAW}/NfipPoliciesV3.parquet')
""").fetchone()
print(f"distinct countyCode: {pagg[0]:,}")
print(f"distinct state: {pagg[1]:,}")
print(f"policyEffectiveDate range: {pagg[2]} .. {pagg[3]}")
print(f"null countyCode: {pagg[4]:,}")

print("\nDONE")
