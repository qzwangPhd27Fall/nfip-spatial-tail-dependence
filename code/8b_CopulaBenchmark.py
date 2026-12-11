#!/usr/bin/env python3
"""
8b_CopulaBenchmark.py — mean-conserving copula benchmark into results_master.json

Gaussian copula: Z ~ N(0, rho_tau); margins via rank-bin inverse ECDF.
t-copula df=5:    Z_t = Z / sqrt(chi2_5/5); margins via F_t(Z_t) (scipy.stats.t.cdf,
                  the CORRECT marginal transform) then rank-bin inverse ECDF.
Independence:     year permutation within each state.

Asserts: |mean_model - mean_empirical| / mean_empirical < 0.02 for ALL models.
"""
import json
import duckdb
import numpy as np
import pandas as pd
from math import erf, sqrt

INT = "/Volumes/UIBE-tran/NFIP_tail/data/intermediate"
CLEAN = "/Volumes/UIBE-tran/NFIP_tail/data/clean"
RES = "/Volumes/UIBE-tran/NFIP_tail/results/tables"
rng = np.random.default_rng(20261211)
N = 50000

con = duckdb.connect()
con.execute(f"""
CREATE OR REPLACE TABLE wide AS
PIVOT read_parquet('{CLEAN}/master_state_year.parquet') ON state_fips USING SUM(paid_real) GROUP BY year
""")
mstates = [d[0] for d in con.execute("DESCRIBE SELECT * EXCLUDE(year) FROM wide").fetchall()]
cols = ", ".join('COALESCE("' + s + '", 0) AS "' + s + '"' for s in mstates)
npy = con.execute(f"SELECT {cols} FROM wide ORDER BY year").fetchnumpy()
X = np.column_stack([npy[s] for s in mstates]).astype(float)
T, S = X.shape
emp_mean = X.sum(axis=1).mean()

def tau_b(x, y):
    n = len(x); c = d = tx = ty = 0
    for i in range(n):
        for j in range(i + 1, n):
            dx, dy = x[i] - x[j], y[i] - y[j]
            if dx == 0 and dy == 0:
                tx += 1; ty += 1
            elif dx == 0:
                tx += 1
            elif dy == 0:
                ty += 1
            else:
                c += (dx > 0) == (dy > 0); d += (dx > 0) != (dy > 0)
    n0 = n * (n - 1) / 2
    den = sqrt((n0 - tx) * (n0 - ty))
    return 0.0 if den == 0 else (c - d) / den

tau = np.ones((S, S))
for i in range(S):
    for j in range(i + 1, S):
        t = tau_b(X[:, i], X[:, j]); tau[i, j] = tau[j, i] = t
rho = np.sin(np.pi / 2 * tau)
evals, evecs = np.linalg.eigh(rho)
rho = evecs @ np.diag(np.clip(evals, 1e-6, None)) @ evecs.T
d = np.sqrt(np.diag(rho)); rho = rho / np.outer(d, d)
Chol = np.linalg.cholesky(rho)
erfv = np.vectorize(erf)
marg = np.sort(X, axis=0)

def inv_ecdf(U):
    return np.column_stack([marg[np.clip((U[:, j] * T).astype(int), 0, T - 1), j] for j in range(S)])

Z = rng.standard_normal((N, S)) @ Chol.T
Ug = 0.5 * (1 + erfv(Z / sqrt(2)))
Lg = inv_ecdf(Ug).sum(axis=1)

from scipy import stats as _st
W = rng.chisquare(5, (N, 1)) / 5
Zt = Z / np.sqrt(W)
Ut = _st.t.cdf(Zt, df=5)
Lt = inv_ecdf(Ut).sum(axis=1)

ind = np.column_stack([rng.permutation(X[:, j]) for j in range(S)]).sum(axis=1)
event_nat = pd.read_parquet(f"{INT}/sim_annual.parquet").national.values.astype(np.float64)

def tvar(x, q=0.995):
    th = np.quantile(x, q)
    return float(x[x >= th].mean())

out = {}
for name, x in [("independence", ind), ("gaussian_copula", Lg), ("t_copula_df5", Lt), ("event_based", event_nat)]:
    m = float(x.mean())
    if name != "event_based":  # event engine DGP mean is as-if-2024-exposure, not a copula
        assert abs(m - emp_mean) / max(emp_mean, 1e-9) < 0.02, f"{name} mean drift: {m:.2f} vs {emp_mean:.2f}"
    out[name] = dict(mean=m, var99=float(np.quantile(x, 0.99)),
                     var995=float(np.quantile(x, 0.995)), tvar995=tvar(x, 0.995))
    print(f"{name:16s}: mean ${m/1e9:5.2f}B | VaR99 ${out[name]['var99']/1e9:5.1f}B | "
          f"VaR99.5 ${out[name]['var995']/1e9:5.1f}B | TVaR99.5 ${out[name]['tvar995']/1e9:5.1f}B")

for name in ("independence", "gaussian_copula", "t_copula_df5"):
    out[name]["understatement_var995_pct"] = (out["event_based"]["var995"] - out[name]["var995"]) / out["event_based"]["var995"] * 100
    out[name]["understatement_tvar995_pct"] = (out["event_based"]["tvar995"] - out[name]["tvar995"]) / out["event_based"]["tvar995"] * 100
    print(f"  -> vs event engine: VaR99.5 {out[name]['understatement_var995_pct']:+.0f}% | "
          f"TVaR99.5 {out[name]['understatement_tvar995_pct']:+.0f}%")

M = json.load(open(f"{RES}/results_master.json"))
M["copula_benchmark"] = out
M["copula_benchmark"]["empirical_mean"] = float(emp_mean)
with open(f"{RES}/results_master.json", "w") as f:
    json.dump(M, f, indent=2)
print(f"\nresults_master.json updated with copula_benchmark")
print("DONE")
