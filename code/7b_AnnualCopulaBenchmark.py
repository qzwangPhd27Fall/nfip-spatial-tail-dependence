#!/usr/bin/env python3
"""
7b_AnnualCopulaBenchmark.py

Traditional annual-aggregate copula benchmarks vs event-based engine:
- Gaussian copula on annual ranks (correlation from Kendall tau, sin transform)
- Student-t copula (df=5) with same correlation
- Margins: empirical state CDFs (rank resampling)
- National VaR99 / VaR99.5 / TVaR99.5 under each model

Quantifies how much annual copulas understate event-based tail risk.

Outputs: results/tables/copula_benchmark.json
Date: 2026-12-11
"""
import json
import duckdb
import numpy as np
import pandas as pd

INT = "/Volumes/UIBE-tran/NFIP_tail/data/intermediate"
CLEAN = "/Volumes/UIBE-tran/NFIP_tail/data/clean"
RES = "/Volumes/UIBE-tran/NFIP_tail/results/tables"
rng = np.random.default_rng(20261211)
N = 50000

con = duckdb.connect()
con.execute(f"""
CREATE OR REPLACE TABLE wide AS
PIVOT read_parquet('{CLEAN}/master_state_year.parquet')
ON state_fips USING SUM(paid_real)
GROUP BY year
""")
states = [d[0] for d in con.execute("DESCRIBE SELECT * EXCLUDE(year) FROM wide").fetchall()]
cols = ", ".join('COALESCE("' + s + '", 0) AS "' + s + '"' for s in states)
npy = con.execute(f"SELECT {cols} FROM wide ORDER BY year").fetchnumpy()
X = np.column_stack([npy[s] for s in states]).astype(float)  # T x S
T, S = X.shape

# Kendall tau matrix -> Pearson correlation for Gaussian copula (sin transform)
def kendall_tau_b(x, y):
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

tau = np.ones((S, S))
for i in range(S):
    for j in range(i + 1, S):
        t = kendall_tau_b(X[:, i], X[:, j])
        tau[i, j] = tau[j, i] = t
rho = np.sin(np.pi / 2 * tau)
# regularize to PSD
evals, evecs = np.linalg.eigh(rho)
evals = np.clip(evals, 1e-6, None)
rho_psd = evecs @ np.diag(evals) @ evecs.T
d = np.sqrt(np.diag(rho_psd))
rho_psd = rho_psd / np.outer(d, d)

# margins: empirical CDF per state (with jitter for ties)
marg_sorted = np.sort(X, axis=0)
def emp_margins(z, col):
    v = marg_sorted[:, col]
    return np.interp(z, v, np.linspace(0, 1, len(v)))

from math import erf as _erf
erf_v = np.vectorize(_erf)

Lg = np.zeros((N, S)); Lt = np.zeros((N, S))
Chol = np.linalg.cholesky(rho_psd)
Z = rng.standard_normal((N, S)) @ Chol.T
Ug = 0.5 * (1 + erf_v(Z / np.sqrt(2)))
W = rng.chisquare(5, (N, 1)) / 5
Zt = Z / np.sqrt(W)
Ut = 0.5 * (1 + erf_v(Zt / np.sqrt(2)))
grid = np.linspace(0, 1, T)
for j in range(S):
    Lg[:, j] = np.interp(Ug[:, j], grid, marg_sorted[:, j])
    Lt[:, j] = np.interp(Ut[:, j], grid, marg_sorted[:, j])

sim = pd.read_parquet(f"{INT}/sim_annual.parquet")
event_nat = sim.national.values
gauss_nat = Lg.sum(axis=1)
t_nat = Lt.sum(axis=1)
# independence benchmark: shuffle years within state
ind = np.column_stack([rng.permutation(X[:, j]) for j in range(S)]).sum(axis=1)

def tvar(x, q=0.995):
    th = np.quantile(x, q)
    return x[x >= th].mean()

out = {}
for name, x in [("independence", ind), ("gaussian_copula", gauss_nat),
                ("t_copula_df5", t_nat), ("event_based", event_nat)]:
    out[name] = dict(
        mean=float(x.mean()),
        var99=float(np.quantile(x, 0.99)),
        var995=float(np.quantile(x, 0.995)),
        tvar995=float(tvar(x, 0.995)),
    )
    print(f"{name:16s}: mean ${out[name]['mean']/1e9:6.1f}B | VaR99 ${out[name]['var99']/1e9:6.1f}B | "
          f"VaR99.5 ${out[name]['var995']/1e9:6.1f}B | TVaR99.5 ${out[name]['tvar995']/1e9:6.1f}B")

for name in ("independence", "gaussian_copula", "t_copula_df5"):
    gap_v = (out["event_based"]["var995"] - out[name]["var995"]) / out["event_based"]["var995"]
    gap_t = (out["event_based"]["tvar995"] - out[name]["tvar995"]) / out["event_based"]["tvar995"]
    out[name]["understatement_var995_pct"] = float(gap_v * 100)
    out[name]["understatement_tvar995_pct"] = float(gap_t * 100)
    print(f"  -> understates event-based VaR99.5 by {gap_v*100:.0f}% | TVaR99.5 by {gap_t*100:.0f}%")

with open(f"{RES}/copula_benchmark.json", "w") as f:
    json.dump(out, f, indent=2)
print(f"\nsaved {RES}/copula_benchmark.json")
print("DONE")
