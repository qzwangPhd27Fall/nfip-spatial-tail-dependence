#!/usr/bin/env python3
"""
3a_TailDependence.py (v3 — referee-corrected measures)

- chi_cond(u) = P(both exceed) / (1-u); independence benchmark 1-u
- chi_jac(u)  = P(both) / P(at least one); benchmark (1-u)/(1+u)
- bar_chi(u)  = 2*log(1-u)/log(P(both)) - 1 (asymptotic independence)
- Kendall tau-b
- Moving-block bootstrap (b=3, b=4) SE for chi_cond
- z-test vs benchmark + Benjamini-Hochberg FDR (1,275 pairs)

Inputs:  data/clean/master_state_year.parquet
Outputs: data/intermediate/pairwise_dependence.csv
Date: 2026-12-11
"""
import csv
import duckdb
import numpy as np
from math import erf, sqrt

CLEAN = "/Volumes/UIBE-tran/NFIP_tail/data/clean"
INT = "/Volumes/UIBE-tran/NFIP_tail/data/intermediate"
rng = np.random.default_rng(42)
con = duckdb.connect()


def kendall_tau_b(x, y):
    x = np.asarray(x, float); y = np.asarray(y, float)
    n = len(x); conc = disc = 0; tx = ty = 0
    for i in range(n):
        for j in range(i + 1, n):
            dx = x[i] - x[j]; dy = y[i] - y[j]
            if dx == 0 and dy == 0:
                tx += 1; ty += 1
            elif dx == 0:
                tx += 1
            elif dy == 0:
                ty += 1
            else:
                conc += (dx > 0) == (dy > 0)
                disc += (dx > 0) != (dy > 0)
    n0 = n * (n - 1) / 2
    denom = np.sqrt((n0 - tx) * (n0 - ty))
    return 0.0 if denom == 0 else (conc - disc) / denom


def both_prob(x, y, u):
    qx, qy = np.quantile(x, u), np.quantile(y, u)
    return ((x > qx) & (y > qy)).mean()


def measures(x, y, u):
    pb = both_prob(x, y, u)
    chi_c = pb / (1 - u) if pb > 0 else np.nan
    chi_j = pb / (2 * (1 - u) - pb) if pb > 0 else 0.0
    ln = np.log(1 - u)
    bar = 2 * ln / np.log(pb) - 1 if (pb > 0 and pb < 1) else np.nan
    return chi_c, chi_j, bar, pb


def block_bootstrap(x, y, u, b, B=300):
    n = len(x)
    ests = np.empty(B)
    for k in range(B):
        nb = int(np.ceil(n / b))
        idx = np.concatenate([np.arange(s, s + b) % n
                              for s in rng.integers(0, n - b + 1, nb)])[:n]
        ests[k] = measures(x[idx], y[idx], u)[0]
    return np.nanmean(ests), np.nanstd(ests)


con.execute(f"""
CREATE OR REPLACE TABLE wide AS
PIVOT read_parquet('{CLEAN}/master_state_year.parquet')
ON state_fips USING SUM(paid_real)
GROUP BY year
""")
states = [d[0] for d in con.execute("DESCRIBE SELECT * EXCLUDE(year) FROM wide").fetchall()]
cols = ", ".join('COALESCE("' + s + '", 0) AS "' + s + '"' for s in states)
npy = con.execute(f"SELECT {cols} FROM wide ORDER BY year").fetchnumpy()
X = np.column_stack([npy[s] for s in states]).astype(float)
T, S = X.shape
print(f"wide: {T} yrs x {S} states")

U = 0.85
BENCH_C = 1 - U
BENCH_J = (1 - U) / (1 + U)

rows = []
for i in range(S):
    for j in range(i + 1, S):
        x, y = X[:, i], X[:, j]
        cc, cj, bc, pb = measures(x, y, U)
        _, se3 = block_bootstrap(x, y, U, 3)
        _, se4 = block_bootstrap(x, y, U, 4)
        rows.append(dict(
            state_a=states[i], state_b=states[j],
            tau=kendall_tau_b(x, y),
            chi_cond=cc, chi_jaccard=cj, bar_chi=bc, both_prob=pb,
            chi_cond_se_b3=se3, chi_cond_se_b4=se4,
            bench_cond=BENCH_C, bench_jaccard=BENCH_J,
        ))

with open(f"{INT}/pairwise_dependence.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    w.writeheader(); w.writerows(rows)
print(f"saved {len(rows):,} pairs")

cc = np.array([r["chi_cond"] for r in rows])
cj = np.array([r["chi_jaccard"] for r in rows])
bc = np.array([r["bar_chi"] for r in rows])
tau = np.array([r["tau"] for r in rows])
se3 = np.array([r["chi_cond_se_b3"] for r in rows])

print("\n=== corrected measures at u=0.85 ===")
print(f"chi_cond: mean {np.nanmean(cc):.4f} | median {np.nanmedian(cc):.4f} | benchmark = {BENCH_C:.2f}")
print(f"chi_jaccard: mean {np.nanmean(cj):.4f} | benchmark = {BENCH_J:.4f}")
print(f"bar_chi: mean {np.nanmean(bc):.4f} | median {np.nanmedian(bc):.4f}")
print(f"mean excess chi_cond over benchmark: {np.nanmean(cc - BENCH_C):+.4f}")

z = (cc - BENCH_C) / np.maximum(se3, 1e-9)
pvals = 1 - 0.5 * (1 + np.array([erf(v / sqrt(2)) for v in z]))
order = np.argsort(pvals)
m = len(pvals)
adj = np.empty(m); prev = 1.0
for rank in range(m, 0, -1):
    k = order[rank - 1]
    prev = min(prev, pvals[k] * m / rank)
    adj[k] = prev
print(f"z-test vs benchmark: p<0.05 raw {int((pvals < 0.05).sum())} | BH-FDR<0.05 {int((adj < 0.05).sum())} / {m}")

print("\ntop 10 pairs by chi_cond:")
for k in np.argsort(-cc)[:10]:
    print(f"  {rows[k]['state_a']}-{rows[k]['state_b']}: tau={rows[k]['tau']:.3f} "
          f"chi_cond={rows[k]['chi_cond']:.3f} bar_chi={rows[k]['bar_chi']:.3f} (se {rows[k]['chi_cond_se_b3']:.3f})")

print("\nDONE")
