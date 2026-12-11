#!/usr/bin/env python3
"""
6s_PricingAccuracy.py — Topic 1 teacher-feedback computations

1. Exchangeable annual copula benchmarks (Gaussian + t5, shared rho_bar)
2. Per-state layer pricing under 5 models (indep, gauss-emp, t5-emp,
   exch-gauss, exch-t) at attachment quantiles {.90,.925,.95,.975,.99}
3. Equilibrium-premium back-substitution vs event-engine benchmark:
   A+, A-, IMA per model (national + LA-MS / NJ-NY corridors + weak inland)
4. Seasonality: Aug-Oct share of named-event claims vs background claims

Outputs: results/tables/pricing_accuracy.json
"""
import duckdb
import numpy as np
import pandas as pd
import json

INT = "/Volumes/UIBE-tran/NFIP_tail/data/intermediate"
CLEAN = "/Volumes/UIBE-tran/NFIP_tail/data/clean"
RAW = "/Volumes/UIBE-tran/NFIP_tail/data/raw"
RES = "/Volumes/UIBE-tran/NFIP_tail/results/tables"
rng = np.random.default_rng(20261211)
N = 50000
NU = 5.0
QGRID = [0.90, 0.95]

con = duckdb.connect()
sy = con.execute(f"SELECT * FROM read_parquet('{CLEAN}/master_state_year.parquet')").fetchdf()
print("master_state_year cols:", list(sy.columns))
loss_col = next(c for c in ("paid_real", "paid_total", "paid", "loss") if c in sy.columns)
year_col = next(c for c in ("year", "yr") if c in sy.columns)
state_col = next(c for c in ("state_fips", "state") if c in sy.columns)
sy = sy[[state_col, year_col, loss_col]].rename(columns={state_col: "state_fips", year_col: "year", loss_col: "loss"})
sy["state_fips"] = sy.state_fips.astype(str).str.zfill(2)
sy = sy[sy.state_fips.str.len() == 2]
sy = sy[sy.state_fips.isin([f"{i:02d}" for i in range(1, 57)])]
wide = sy.pivot(index="year", columns="state_fips", values="loss").sort_index().fillna(0.0)
states = [c for c in wide.columns if c.isdigit()]
wide = wide[states].astype(float)
T = len(wide)
L_emp = wide.values  # T x S
emp_mean = L_emp.mean(axis=0)
emp_sd = L_emp.std(axis=0)
print(f"panel: {T} years x {len(states)} states | mean annual loss ${L_emp.sum(axis=1).mean()/1e9:.2f}B")

# ---- marginal: piecewise-linear inverse ECDF (continuous, no mass at max) ----
def inv_ecdf(U, xs):
    """Piecewise-linear inverse ECDF with phantom tail point:
    support extended to xs[-1]*1.05 with the top bin carrying mass 1/T.
    Avoids pinning all top-bin mass at the observed maximum."""
    T = len(xs)
    xs = np.append(xs, xs[-1] * 1.05)
    out = np.empty(U.shape, dtype=float)
    for i in range(T):
        mask = (U >= i / T) & (U < (i + 1) / T)
        out[mask] = xs[i] + (U[mask] - i / T) * T * (xs[i + 1] - xs[i])
    out[U >= 1.0 - 1e-15] = xs[-1]
    return out

def marginal_transform(Z):
    """Z: N x S standard normal; map via each state's empirical CDF (discrete,
    exactly mean-conserving up to MC noise)."""
    U = __import__("scipy").stats.norm.cdf(Z)
    out = np.empty_like(U)
    for s in range(len(states)):
        xs = np.sort(L_emp[:, s])
        out[:, s] = xs[np.clip(np.floor(U[:, s] * T).astype(int), 0, T - 1)]
    return out

# ---- correlations: empirical normal-score rho, exchangeable rho_bar ----
from scipy.stats import norm as _norm
R = np.corrcoef(L_emp, rowvar=False)
R = np.clip(R, -0.999, 0.999)
# nearest positive-definite projection (eigenvalue flooring, Higham-style)
w, V = np.linalg.eigh(R)
w = np.maximum(w, 1e-4)
R = V @ np.diag(w) @ V.T
d = np.sqrt(np.diag(R))
R = R / np.outer(d, d)
rho_bar = R[np.triu_indices(len(states), 1)].mean()
R_exch = np.full((len(states), len(states)), rho_bar)
np.fill_diagonal(R_exch, 1.0)
print(f"empirical rho mean (off-diag): {rho_bar:.3f}")

def sim_gauss(Rmat, n=N):
    L_chol = np.linalg.cholesky(Rmat + 1e-9 * np.eye(len(states)))
    Z = rng.standard_normal((n, len(states))) @ L_chol.T
    return marginal_transform(Z)

def sim_t(Rmat, nu=NU, n=N):
    L_chol = np.linalg.cholesky(Rmat + 1e-9 * np.eye(len(states)))
    Z = rng.standard_normal((n, len(states))) @ L_chol.T
    V = rng.chisquare(nu, n) / nu
    X = Z / np.sqrt(V)[:, None]
    U = __import__("scipy").stats.t.cdf(X, nu)
    out = np.empty_like(U)
    for s in range(len(states)):
        xs = np.sort(L_emp[:, s])
        out[:, s] = xs[np.clip(np.floor(U[:, s] * T).astype(int), 0, T - 1)]
    return out

# event-engine benchmark (existing sims)
eng = con.execute(f"SELECT * FROM read_parquet('{INT}/sim_state_annual.parquet')").fetchdf()
eng_states = [c for c in eng.columns if str(c).isdigit()]
eng = eng[eng_states].astype(float).values
if eng.shape[1] != len(states):
    eng = eng[:, :len(states)]
n_eng = eng.shape[0]
print(f"event engine sims: {n_eng} x {eng.shape[1]}")

# independence: raw bootstrap (discrete marginals, exact mean)
ind = np.column_stack([L_emp[rng.integers(0, T, N), s] for s in range(len(states))])

models = {
    "indep": ind,
    "gauss_emp": sim_gauss(R),
    "t5_emp": sim_t(R),
    "exch_gauss": sim_gauss(R_exch),
    "exch_t": sim_t(R_exch),
}

def nat_metrics(L):
    tot = L.sum(axis=1)
    return dict(mean=float(tot.mean()), vaR995=float(np.quantile(tot, 0.995)),
                tvaR995=float(tot[tot >= np.quantile(tot, 0.995)].mean()))

def layer_price(L, q):
    """annual expected layer cost above per-state VaR_q, summed over states ($)."""
    v = np.quantile(L, q, axis=0)
    return np.maximum(L - v, 0).sum(axis=1)  # per-year national layer cost

def per_state_layer(L, q):
    v = np.quantile(L, q, axis=0)
    return np.maximum(L - v, 0).mean(axis=0)  # per-state mean layer cost

out = dict(meta=dict(N=N, seed=20261211, n_states=int(len(states)), n_years=T,
                     qgrid=QGRID, rho_bar=float(rho_bar), nu=NU,
                     states=states),
           national={}, ima={}, per_state={}, seasonality={})

for mname, L in models.items():
    out["national"][mname] = nat_metrics(L)
    dev = abs(L.mean(axis=0) - emp_mean)
    rel = dev / np.maximum(emp_mean, 1e-9)
    nat_dev = abs(L.sum(axis=1).mean() - L_emp.sum(axis=1).mean()) / L_emp.sum(axis=1).mean()
    print(f"  [{mname}] national mean dev {nat_dev*100:.3f}% | max state rel dev {rel.max()*100:.1f}%")
    assert nat_dev < 0.02, f"{mname} national mean not conserved"

# IMA vs event engine (benchmark), per attachment quantile
ENG = eng
bench = {q: per_state_layer(ENG, q) for q in QGRID}
tot_bench = {q: float(bench[q].sum()) for q in QGRID}
out["ima"]["bench_total"] = {str(q): tot_bench[q] for q in QGRID}
corridors = {
    "LA_MS": [s for s in states if s in ("22", "28")],
    "NJ_NY": [s for s in states if s in ("34", "36")],
    "weak_inland": [s for s in states if s in ("19", "31", "46")],
    "all": states,
}
for mname, L in models.items():
    Aplus = Aminus = 0.0
    corr_ima = {}
    for cname, clist in corridors.items():
        idx = [states.index(s) for s in clist if s in states]
        Ap = Am = 0.0
        for q in QGRID:
            pm = per_state_layer(L, q)[idx]
            pe = bench[q][idx]
            Ap += np.maximum(pm - pe, 0).sum()
            Am += np.maximum(pe - pm, 0).sum()
        corr_ima[cname] = dict(Aplus=float(Ap), Aminus=float(Am), IMA=float(Ap + Am))
    for q in QGRID:
        pm = per_state_layer(L, q)
        pe = bench[q]
        Aplus += np.maximum(pm - pe, 0).sum()
        Aminus += np.maximum(pe - pm, 0).sum()
    out["ima"][mname] = dict(Aplus=float(Aplus), Aminus=float(Aminus), IMA=float(Aplus + Aminus),
                             IMA_pct=float((Aplus + Aminus) / max(sum(tot_bench.values()), 1e-12) * 100),
                             by_corridor=corr_ima)

# per-state deviation profiles at q=0.95 for selected states
sel = [s for s in states if s in ("22", "28", "34", "36", "12", "48", "19", "31")]
if not sel:
    sel = states[:8]
for mname, L in models.items():
    p95 = per_state_layer(L, 0.95)
    b95 = bench[0.95]
    out["per_state"][mname] = {s: float(p95[states.index(s)] / max(b95[states.index(s)], 1e-12) - 1)
                               for s in sel}

# ---- seasonality from raw claims ----
cl = con.execute(f"""
SELECT month(dateOfLoss) AS m, SUM(amountPaidOnBuildingClaim + amountPaidOnContentsClaim) AS paid,
       SUM(CASE WHEN floodEvent IS NOT NULL THEN amountPaidOnBuildingClaim + amountPaidOnContentsClaim ELSE 0 END) AS named_paid
FROM read_parquet('{RAW}/NfipClaimsV3.parquet')
WHERE year(dateOfLoss) BETWEEN 1990 AND 2024
GROUP BY 1 ORDER BY 1
""").fetchdf()
tot = cl.paid.sum()
named = cl.named_paid.sum()
as_ = cl[cl.m.isin([8, 9, 10])].paid.sum()
as_named = cl[cl.m.isin([8, 9, 10])].named_paid.sum()
q3 = cl[cl.m.isin([7, 8, 9])].paid.sum()
out["seasonality"] = dict(
    aug_oct_share=float(as_ / tot), aug_oct_named_share=float(as_named / max(named, 1e-12)),
    q3_share=float(q3 / tot), named_share=float(named / tot))

with open(f"{RES}/pricing_accuracy.json", "w") as f:
    json.dump(out, f, indent=2)

print("\nnational VaR99.5 / TVaR99.5 ($B):")
for mname, m in out["national"].items():
    print(f"  {mname:10s} {m['vaR995']/1e9:7.1f} / {m['tvaR995']/1e9:7.1f}")
print("\nIMA vs event engine (A+, A-, IMA in $B per year; % of bench layer prem):")
for mname, m in out["ima"].items():
    if mname == "bench_total":
        continue
    print(f"  {mname:10s} A+ {m['Aplus']/1e6:8.0f}M  A- {m['Aminus']/1e6:8.0f}M  IMA {m['IMA']/1e6:8.0f}M  ({m['IMA_pct']:.1f}%)")
print("\nseasonality:")
for k, v in out["seasonality"].items():
    print(f"  {k}: {v:.3f}")
print("\nsaved pricing_accuracy.json | DONE")
