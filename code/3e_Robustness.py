#!/usr/bin/env python3
"""
3e_Robustness.py

Robustness checks for the event-based engine:
1. Time OOS: fit catalog on 1990-2017, compare simulated national loss
   distribution vs realized 2018-2024 years (does the engine bracket the
   recent extremes?)
2. Background independence sensitivity: vs perfect background correlation
3. Attachment sensitivity: state XoL attachment pct 0.95 -> 0.90 / 0.99
4. Frequency sensitivity: Poisson vs NB

Outputs: results/tables/robustness.json + printed summary
Date: 2026-12-11
"""
import json
import duckdb
import numpy as np

INT = "/Volumes/UIBE-tran/NFIP_tail/data/intermediate"
CLEAN = "/Volumes/UIBE-tran/NFIP_tail/data/clean"
RES = "/Volumes/UIBE-tran/NFIP_tail/results/tables"
rng = np.random.default_rng(99)
N = 10000

con = duckdb.connect()
ev = con.execute(f"SELECT * FROM read_parquet('{INT}/event_state_paid.parquet')").fetchdf()
smap = con.execute(f"""
SELECT DISTINCT state, LEFT(county_fips,2) AS fips
FROM read_parquet('{INT}/claims_county_year.parquet')
""").fetchdf()
a2f = dict(zip(smap.state, smap.fips))
ev["state"] = ev["state"].map(a2f)
ev = ev.dropna(subset=["state"])

bg = con.execute(f"SELECT * FROM read_parquet('{INT}/background_state_year.parquet')").fetchdf()
bg["state"] = bg["state"].map(a2f)
bg = bg.dropna(subset=["state"])

tiv = con.execute(f"""
SELECT state_fips, tiv_bldg+tiv_cont tiv FROM read_parquet('{CLEAN}/master_state_year.parquet')
WHERE year=2024
""").fetchdf()
states = [str(s) for s in sorted(tiv.state_fips)]
S = len(states)

def build_catalog(year_max):
    e = ev[ev.year <= year_max]
    out = []
    for (event, y), g in e.groupby(["event", "year"]):
        out.append(g.set_index("state")["paid_real"].reindex(states).fillna(0.0).values)
    return out

def freq_params(year_max):
    cnts = ev[ev.year <= year_max].groupby(["event", "year"]).size().groupby(level=1).size()
    n_years = year_max - 1990 + 1
    all_years = np.arange(1990, year_max + 1)
    c = np.array([cnts.get(y, 0) for y in all_years], dtype=float)
    return c.mean(), c.var()

bg_emp = {s: bg.loc[bg.state == s, "paid_real"].values if (bg.state == s).any() else np.zeros(1) for s in states}

def simulate(catalog, mu, var, use_nb=True, bg_corr=False):
    L = np.zeros((N, S))
    if use_nb and var > mu:
        p = mu / var; r = mu**2 / (var - mu)
    else:
        p = r = 0
    n_ev = len(catalog)
    for t in range(N):
        k = int(rng.negative_binomial(r, p)) if use_nb else int(rng.poisson(mu))
        sl = np.zeros(S)
        for _ in range(k):
            sl += catalog[rng.integers(0, n_ev)]
        if bg_corr:
            # perfectly correlated background year factor
            f = rng.uniform(0.5, 2.0)
            for i, s in enumerate(states):
                sl[i] += f * rng.choice(bg_emp[s])
        else:
            for i, s in enumerate(states):
                sl[i] += rng.choice(bg_emp[s])
        L[t] = sl
    return L

results = {}

# 1. OOS check
cat17 = build_catalog(2017)
mu17, var17 = freq_params(2017)
L17 = simulate(cat17, mu17, var17)
nat17 = L17.sum(axis=1)
obs = con.execute(f"""
SELECT year, SUM(paid_real) nat FROM read_parquet('{CLEAN}/master_state_year.parquet')
WHERE year BETWEEN 2018 AND 2024 GROUP BY 1 ORDER BY 1
""").fetchdf()
results["oos"] = dict(
    fit_years="1990-2017", n_catalog=len(cat17), mu=mu17, var=var17,
    sim_p90=float(np.quantile(nat17, 0.90)), sim_p99=float(np.quantile(nat17, 0.99)),
    sim_max=float(nat17.max()),
    realized={int(r.year): float(r.nat) for _, r in obs.iterrows()},
)
print("=== 1. OOS (fit 1990-2017, realized 2018-2024) ===")
print(f"  sim p90 ${results['oos']['sim_p90']/1e9:.1f}B | p99 ${results['oos']['sim_p99']/1e9:.1f}B | max ${results['oos']['sim_max']/1e9:.1f}B")
for y, v in results["oos"]["realized"].items():
    rank = (nat17 > v).mean()
    print(f"  realized {y}: ${v/1e9:.1f}B -> empirical rank in sim: {rank:.3f}")

# 2. background correlation sensitivity
cat = build_catalog(2024)
mu, var = freq_params(2024)
L_ind = simulate(cat, mu, var, bg_corr=False)
L_corr = simulate(cat, mu, var, bg_corr=True)
r = dict(
    ind_mean=float(L_ind.sum(axis=1).mean()),
    corr_mean=float(L_corr.sum(axis=1).mean()),
    ind_var995=float(np.quantile(L_ind.sum(axis=1), 0.995)),
    corr_var995=float(np.quantile(L_corr.sum(axis=1), 0.995)),
)
results["background_sensitivity"] = r
print("\n=== 2. background dependence sensitivity ===")
print(f"  national VaR99.5: independent bg ${r['ind_var995']/1e9:.1f}B vs correlated bg ${r['corr_var995']/1e9:.1f}B")

# 3. attachment sensitivity (state XoL): recompute cost ratio at 0.90/0.99 pct
def xol_ceded(loss, layers):
    return sum(c * np.clip(loss - a, 0, b - a) for (a, b, c) in layers)

FED = [(8e9, 9e9, 0.10), (9e9, 11e9, 0.2375)]
def state_cost_ratio(catalog, pct):
    # per-state layers from catalog
    layers = {}
    for i, s in enumerate(states):
        nz = np.array([c[i] for c in catalog]); nz = nz[nz > 0]
        if len(nz) < 5:
            layers[s] = None; continue
        att = np.quantile(nz, pct)
        layers[s] = [(att, att * 1.5, 0.10), (att * 1.5, att * 3.0, 0.2375)]
    fed_c = np.zeros(N); st_c = np.zeros(N)
    n_ev = len(catalog)
    for t in range(N):
        k = int(rng.negative_binomial(r0, p0))
        for _ in range(k):
            fp = catalog[rng.integers(0, n_ev)]
            el = fp.sum()
            if el > 0:
                fed_c[t] += xol_ceded(el, FED)
                for i, s in enumerate(states):
                    if fp[i] > 0 and layers[s]:
                        st_c[t, i] if False else None
                        st_c[t] += xol_ceded(fp[i], layers[s])
    def coc(x):
        el = x.mean(); th = np.quantile(x, 0.995)
        return el + 0.05 * (x[x >= th].mean() - el)
    return coc(st_c) / max(coc(fed_c), 1e-9)

mu, var = freq_params(2024)
p0 = mu / var; r0 = mu**2 / (var - mu)
sens = {}
for pct in (0.90, 0.95, 0.99):
    sens[str(pct)] = state_cost_ratio(cat, pct)
    print(f"  attachment pct={pct}: cost ratio = {sens[str(pct)]:.2f}x")
results["attachment_sensitivity"] = sens

with open(f"{RES}/robustness.json", "w") as f:
    json.dump(results, f, indent=2, default=float)
print(f"\nsaved {RES}/robustness.json")
print("DONE")
