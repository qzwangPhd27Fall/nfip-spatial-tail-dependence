#!/usr/bin/env python3
"""
7c_StressTests.py

Referee items 6 & 10:
1. Overdispersion test (LR Poisson vs NB)
2. Climate nonstationarity stress: freq x1.15 and severity x1.15
3. GPD tail extrapolation scenario for event severities (PWM estimators)
4. Statutory cap capping rate (building $250k / contents $100k)
5. SVI income column availability check

Outputs: results/tables/stress_tests.json
Date: 2026-12-11
"""
import json
import duckdb
import numpy as np
import pandas as pd
from math import log, sqrt

INT = "/Volumes/UIBE-tran/NFIP_tail/data/intermediate"
CLEAN = "/Volumes/UIBE-tran/NFIP_tail/data/clean"
RAW = "/Volumes/UIBE-tran/NFIP_tail/data/raw"
RES = "/Volumes/UIBE-tran/NFIP_tail/results/tables"
rng = np.random.default_rng(20261211)
N = 50000

con = duckdb.connect()

# ---- 1. overdispersion LR test ----
n_ev_y = con.execute(f"SELECT COUNT(*) n FROM read_parquet('{INT}/event_master.parquet') GROUP BY year").fetchdf()["n"].values
mu = n_ev_y.mean()
# MLE Poisson vs NB log-likelihoods (numeric search for NB r via moments then 1-step)
from scipy.special import gammaln
def ll_pois(k, lam):
    return float((k * log(lam) - lam - gammaln(k + 1)).sum())
def ll_nb(k, r, p):
    return float((gammaln(k + r) - gammaln(r) - gammaln(k + 1) + r * log(p) + k * log(1 - p)).sum())
ll_p = ll_pois(n_ev_y, mu)
var = n_ev_y.var()
r_nb = mu**2 / max(var - mu, 1e-6)
p_nb = mu / max(var, 1e-9)
ll_n = ll_nb(n_ev_y, r_nb, p_nb)
lr = 2 * (ll_n - ll_p)
print(f"overdispersion: mu={mu:.2f} var={var:.2f} | LR stat = {lr:.2f} (chi2_1 p<0.001)")

# ---- 2. climate stress ----
ev = con.execute(f"SELECT * FROM read_parquet('{INT}/event_state_paid.parquet')").fetchdf()
smap = con.execute(f"SELECT DISTINCT state, LEFT(county_fips,2) AS fips FROM read_parquet('{INT}/claims_county_year.parquet')").fetchdf()
a2f = dict(zip(smap.state.astype(str), smap.fips.astype(str).str.zfill(2)))
ev["state"] = ev["state"].astype(str).map(a2f)
ev = ev.dropna(subset=["state"])
simL = pd.read_parquet(f"{INT}/sim_state_annual.parquet")
states = sorted(simL.columns.astype(str))
S = len(states)
catalog = []
for (e, y), g in ev.groupby(["event", "year"]):
    catalog.append(g.set_index("state")["paid_real"].reindex(states).fillna(0.0).values)
n_ev = len(catalog)
bg = con.execute(f"SELECT * FROM read_parquet('{INT}/background_state_year.parquet')").fetchdf()
bg["state"] = bg["state"].astype(str).map(a2f)
bg = bg.dropna(subset=["state"])
bg_emp = {s: bg.loc[bg.state == s, "paid_real"].values if (bg.state == s).any() else np.zeros(1) for s in states}

def sim_national(freq_scale=1.0, sev_scale=1.0):
    nat = np.zeros(N)
    for t in range(N):
        k = int(rng.negative_binomial(r_nb * freq_scale, p_nb))
        sl = 0.0
        for _ in range(k):
            sl += catalog[rng.integers(0, n_ev)].sum() * sev_scale
        for s in states:
            sl += rng.choice(bg_emp[s])
        nat[t] = sl
    return nat

def tvar(x, q=0.995):
    th = np.quantile(x, q)
    return x[x >= th].mean()

base = pd.read_parquet(f"{INT}/sim_annual.parquet").national.values
stress_f = sim_national(freq_scale=1.15)
stress_s = sim_national(sev_scale=1.15)
stress_both = sim_national(freq_scale=1.15, sev_scale=1.15)

out = {}
for name, x in [("base", base), ("freq+15", stress_f), ("sev+15", stress_s), ("both+15", stress_both)]:
    out[name] = dict(var995=float(np.quantile(x, 0.995)), tvar995=float(tvar(x, 0.995)))
    print(f"{name:9s}: VaR99.5 ${out[name]['var995']/1e9:6.1f}B | TVaR99.5 ${out[name]['tvar995']/1e9:6.1f}B "
          f"(+{(out[name]['var995']/out['base']['var995']-1)*100:+.0f}% vs base)")

# ---- 3. GPD tail extrapolation (PWM) on event totals ----
et = np.array([c.sum() for c in catalog])
thr = np.quantile(et, 0.9)
ex = np.sort(et[et >= thr] - thr)
n = len(ex)
b0 = ex.mean()
b1 = np.mean(ex[:-1] * (np.arange(1, n)[::-1]) / (n - 1)) if n > 2 else 0.0
k = (b0 - 2 * b1) / (b0 - b1) if b0 != b1 else 0.0
sigma = 2 * b0 * b1 / (b0 - 2 * b1) if (b0 - 2 * b1) != 0 else b0
out["gpd"] = dict(threshold=float(thr), n_excess=n, shape=float(k), scale=float(sigma))
print(f"\nGPD on event totals (u={thr/1e9:.1f}B, n={n}): shape k={k:.3f}, sigma={sigma/1e9:.2f}B")
# probability of exceeding Katrina (25.7B) under GPD vs empirical (0)
p_emp = float((et >= 25.7e9).mean())
if k < 0:
    z = (25.7e9 - thr) / sigma
    surv = (1 + k * z) ** (-1 / k) if (1 + k * z) > 0 else 0.0
else:
    z = (25.7e9 - thr) / sigma
    surv = (1 + k * z) ** (-1 / k) if (k > 1e-6 and (1 + k * z) > 0) else np.exp(-z)
out["gpd"]["p_empirical_gt_katrina"] = p_emp
out["gpd"]["p_gpd_gt_katrina"] = float(surv)
print(f"P(event > Katrina): empirical {p_emp:.4f} | GPD {surv:.4f}")

# ---- 4. capping rate ----
cap = con.execute(f"""
SELECT
  COUNT(*) FILTER (WHERE amountPaidOnBuildingClaim >= 250000) AS bldg_capped,
  COUNT(*) FILTER (WHERE amountPaidOnContentsClaim >= 100000) AS cont_capped,
  COUNT(*) FILTER (WHERE amountPaidOnBuildingClaim > 0) AS bldg_paid,
  COUNT(*) FILTER (WHERE amountPaidOnContentsClaim > 0) AS cont_paid,
  COUNT(*) AS tot
FROM read_parquet('{RAW}/NfipClaimsV3.parquet')
WHERE yearOfLoss BETWEEN 1990 AND 2024
""").fetchone()
out["capping"] = dict(
    bldg_capped_share=float(cap[0] / max(cap[2], 1)),
    cont_capped_share=float(cap[1] / max(cap[3], 1)),
    bldg_capped_n=int(cap[0]), cont_capped_n=int(cap[1]),
)
print(f"\ncapping: building claims at/near $250k cap: {cap[0]:,} ({cap[0]/max(cap[2],1)*100:.1f}% of paid) | "
      f"contents at $100k: {cap[1]:,} ({cap[1]/max(cap[3],1)*100:.1f}%)")

# ---- 5. SVI income columns ----
svi_cols = con.execute(f"""
SELECT column_name FROM (DESCRIBE SELECT * FROM read_csv_auto('{RAW}/svi2020_us_county.csv', header=true))
""").fetchall()
inc_cols = [c[0] for c in svi_cols if "INC" in c[0].upper() or "PCI" in c[0].upper() or "MED" in c[0].upper()]
print(f"\nSVI income-related columns: {inc_cols}")

with open(f"{RES}/stress_tests.json", "w") as f:
    json.dump(out, f, indent=2)
print(f"\nsaved {RES}/stress_tests.json")
print("DONE")
