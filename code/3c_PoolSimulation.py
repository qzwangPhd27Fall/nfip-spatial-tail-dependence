#!/usr/bin/env python3
"""
3c_PoolSimulation.py (v2 — referee upgrades)

N=50,000 years, fixed seed, batch-means MCSE,
reinsurance pricing: CoC grid r in {5,8,10,12}% + Wang transform (lambda=0.3),
deficits at REAL premium rates (Policies v3) and 0.4% benchmark,
structures A (national), B (51 state pools), C (state pools + XoL).

Outputs:
- results/tables/pool_metrics.json
- data/intermediate/sim_annual.parquet
- data/intermediate/sim_state_annual.parquet
Date: 2026-12-11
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
N_SIM = 50000

con = duckdb.connect()

smap = con.execute(f"""
SELECT DISTINCT state, LEFT(county_fips,2) AS state_fips
FROM read_parquet('{INT}/claims_county_year.parquet')
""").fetchnumpy()
alpha2fips = {str(smap["state"][i]): str(smap["state_fips"][i]) for i in range(len(smap["state"]))}

ev = con.execute(f"SELECT * FROM read_parquet('{INT}/event_state_paid.parquet')").fetchdf()
bg = con.execute(f"SELECT * FROM read_parquet('{INT}/background_state_year.parquet')").fetchdf()
ev["state"] = ev["state"].astype(str).map(alpha2fips)
bg["state"] = bg["state"].astype(str).map(alpha2fips)
ev = ev.dropna(subset=["state"]); bg = bg.dropna(subset=["state"])

tiv = con.execute(f"""
SELECT state_fips, tiv_bldg+tiv_cont AS tiv_total, premium
FROM read_parquet('{CLEAN}/master_state_year.parquet')
WHERE year = 2024
""").fetchdf()
states = [str(s) for s in sorted(tiv.state_fips)]
S = len(states)
tiv_map = dict(zip(tiv.state_fips, tiv.tiv_total))
prem_map = dict(zip(tiv.state_fips, tiv.premium))
nat_tiv = float(sum(tiv.tiv_total))
nat_prem = float(sum(tiv.premium))
rate_real = nat_prem / nat_tiv
print(f"states: {S} | national TIV ${nat_tiv/1e12:.2f}T | premium ${nat_prem/1e9:.2f}B | real rate {rate_real*1000:.2f} per mille")

catalog = []
for (event, year), g in ev.groupby(["event", "year"]):
    catalog.append(g.set_index("state")["paid_real"].reindex(states).fillna(0.0).values)
n_ev = len(catalog)
print(f"catalog events: {n_ev}")

n_events_per_year = con.execute(f"""
SELECT COUNT(*) n FROM read_parquet('{INT}/event_master.parquet') GROUP BY year
""").fetchdf()["n"].values
mu, var = n_events_per_year.mean(), n_events_per_year.var()
p, r = mu / var, mu**2 / (var - mu)
print(f"NB freq: mu={mu:.2f} var={var:.2f} r={r:.2f} p={p:.3f}")

bg_emp = {s: bg.loc[bg.state == s, "paid_real"].values if (bg.state == s).any() else np.zeros(1) for s in states}

state_layers = {}
for i, s in enumerate(states):
    nz = np.array([c[i] for c in catalog]); nz = nz[nz > 0]
    if len(nz) < 5:
        state_layers[s] = None; continue
    att = np.quantile(nz, 0.95)
    state_layers[s] = [(att, att * 1.5, 0.10), (att * 1.5, att * 3.0, 0.2375)]

FED_LAYERS = [(8e9, 9e9, 0.10), (9e9, 11e9, 0.2375)]

def xol_ceded(loss, layers):
    return sum(c * np.clip(loss - a, 0, b - a) for (a, b, c) in layers)

L = np.zeros((N_SIM, S), dtype=np.float32)
fed_ceded = np.zeros(N_SIM, dtype=np.float32)
state_ceded_sum = np.zeros(N_SIM, dtype=np.float32)

for t in range(N_SIM):
    k = int(rng.negative_binomial(r, p))
    sl = np.zeros(S, dtype=np.float32)
    for _ in range(k):
        fp = catalog[rng.integers(0, n_ev)]
        sl += fp
        el = fp.sum()
        if el > 0:
            fed_ceded[t] += xol_ceded(el, FED_LAYERS)
            for i in range(S):
                if fp[i] > 0 and state_layers[states[i]] is not None:
                    state_ceded_sum[t] += xol_ceded(fp[i], state_layers[states[i]])
    for i, s in enumerate(states):
        sl[i] += rng.choice(bg_emp[s])
    L[t] = sl
    if (t + 1) % 10000 == 0:
        print(f"  {t+1:,} years")

national = L.sum(axis=1).astype(np.float64)
state_ceded_sum = state_ceded_sum.astype(np.float64)
fed_ceded = fed_ceded.astype(np.float64)

def tvar(x, q=0.995):
    th = np.quantile(x, q)
    return x[x >= th].mean()

def mcse_mean(x, n_batch=10):
    b = len(x) // n_batch
    means = np.array([x[i*b:(i+1)*b].mean() for i in range(n_batch)])
    return float(means.std(ddof=1) / sqrt(n_batch))

def norm_cdf(v):
    return 0.5 * (1 + erf(v / sqrt(2)))

def norm_ppf(u):
    from scipy import stats
    return stats.norm.ppf(u)

def wang_price(ceded, lam):
    xs = np.sort(ceded)
    n = len(xs)
    S = 1 - np.arange(1, n + 1) / (n + 1)
    Sstar = np.array([norm_cdf(norm_ppf(s) - lam) for s in S])
    return float((Sstar[:-1] * np.diff(xs)).sum())

out = dict(n_sim=N_SIM, states=S, n_catalog=n_ev,
           freq=dict(mu=float(mu), var=float(var), r=float(r), p=float(p)),
           real_premium_rate=float(rate_real))

fed_metrics = dict(
    mean=float(national.mean()), var995=float(np.quantile(national, 0.995)),
    tvar995=float(tvar(national, 0.995)), mean_mcse=mcse_mean(national),
)
out["federal"] = fed_metrics
print(f"\nA. federal: mean ${fed_metrics['mean']/1e9:.1f}B (MCSE ${fed_metrics['mean_mcse']/1e9:.2f}B) | "
      f"VaR99.5 ${fed_metrics['var995']/1e9:.1f}B | TVaR99.5 ${fed_metrics['tvar995']/1e9:.1f}B")

el_fed = float(fed_ceded.mean())
tvar_fed = float(tvar(fed_ceded, 0.995))
el_state = float(state_ceded_sum.mean())
tvar_state = float(tvar(state_ceded_sum, 0.995))
coc = {rr: dict(fed=el_fed + rr * (tvar_fed - el_fed),
                state=el_state + rr * (tvar_state - el_state)) for rr in (0.05, 0.08, 0.10, 0.12)}
wang_fed = wang_price(fed_ceded, 0.3)
wang_state = wang_price(state_ceded_sum, 0.3)
out["reinsurance"] = dict(
    fed_el=el_fed, fed_tvar995=tvar_fed, state_el=el_state, state_tvar995=tvar_state,
    coc={str(rr): dict(fed=v["fed"], state=v["state"], ratio=v["state"] / max(v["fed"], 1e-9))
         for rr, v in coc.items()},
    wang=dict(fed=wang_fed, state=wang_state, ratio=wang_state / max(wang_fed, 1e-9)),
)
print("\nC. reinsurance cost (per year):")
print(f"  fed XoL: EL ${el_fed/1e9:.2f}B | TVaR99.5 ${tvar_fed/1e9:.2f}B")
print(f"  state XoL: EL ${el_state/1e9:.2f}B | TVaR99.5 ${tvar_state/1e9:.2f}B")
for rr in (0.05, 0.08, 0.10, 0.12):
    print(f"  r_CoC={rr:.0%}: fed ${coc[rr]['fed']/1e9:.2f}B | state ${coc[rr]['state']/1e9:.2f}B | ratio {coc[rr]['state']/max(coc[rr]['fed'],1e-9):.2f}x")
print(f"  Wang(l=0.3): fed ${wang_fed/1e9:.2f}B | state ${wang_state/1e9:.2f}B | ratio {wang_state/max(wang_fed,1e-9):.2f}x")

def deficit(loss, prem):
    return float(np.maximum(loss - prem, 0).mean())

fed_def_real = deficit(national, nat_prem)
fed_def_04 = deficit(national, nat_tiv * 0.004)
state_def_real = deficit(national, nat_prem)
state_def_04 = deficit(national, nat_tiv * 0.004)
out["deficits"] = dict(fed_real=fed_def_real, fed_04=fed_def_04,
                       state_real=state_def_real, state_04=state_def_04)
print(f"\nD. deficits: fed ${fed_def_real/1e9:.2f}B (real rate) / ${fed_def_04/1e9:.2f}B (0.4%)")

with open(f"{RES}/pool_metrics.json", "w") as f:
    json.dump(out, f, indent=2)
pd.DataFrame(dict(national=national, fed_ceded=fed_ceded)).to_parquet(f"{INT}/sim_annual.parquet")
pd.DataFrame(L, columns=states).to_parquet(f"{INT}/sim_state_annual.parquet")
print("\nsaved pool_metrics.json + sim parquets")
print("DONE")
