#!/usr/bin/env python3
"""
7d_ExposureNorm.py — 1990-2008 exposure-normalization alternative

Per-state log-linear TIV trend (2009-2024, Policies v3) extrapolated back to
1990; factor clipped to [0.55, 1.5] relative to 2009 to bound extrapolation.
Pre-2009 event severities rescaled by the state-year factor; catalog rebuilt;
N=50k simulation rerun for key metrics (national VaR/TVaR, state XoL penalty,
compact penalty, deficits).

Main specification remains pure-CPI (as-if) — this is the robustness arm.

Outputs: results/tables/exposure_norm_metrics.json
Date: 2026-12-11
"""
import json
import duckdb
import numpy as np
import pandas as pd
from math import sqrt

INT = "/Volumes/UIBE-tran/NFIP_tail/data/intermediate"
CLEAN = "/Volumes/UIBE-tran/NFIP_tail/data/clean"
RES = "/Volumes/UIBE-tran/NFIP_tail/results/tables"
rng = np.random.default_rng(20261211)
N = 50000
con = duckdb.connect()

# ---- per-state log-linear TIV trends 2009-2024 ----
tiv = con.execute(f"""
SELECT state_fips, year, SUM(tiv_bldg+tiv_cont) AS tiv
FROM read_parquet('{CLEAN}/master_state_year.parquet')
WHERE year BETWEEN 2009 AND 2024
GROUP BY state_fips, year
""").fetchdf()
tiv["state_fips"] = tiv.state_fips.astype(str).str.zfill(2)
tiv["logtiv"] = np.log(tiv.tiv.replace(0, np.nan))
trends = {}
for s, g in tiv.groupby("state_fips"):
    g = g.dropna(subset=["logtiv"])
    if len(g) < 6:
        trends[s] = 0.0
        continue
    x = g.year - 2009
    b = np.polyfit(x, g.logtiv, 1)[0]
    trends[s] = b
print("state TIV trends (annual log growth, 2009-24):")
print(f"  mean {np.mean(list(trends.values()))*100:+.2f}%/yr | "
      f"min {min(trends.values())*100:+.2f}% | max {max(trends.values())*100:+.2f}%")
print(f"  fastest: {', '.join(f'{s}:{b*100:+.1f}%' for s,b in sorted(trends.items(), key=lambda x:-x[1])[:5])}")

# factor for pre-2009 years, clipped
def factor(s, year):
    b = trends.get(s, 0.0)
    f = np.exp(b * (year - 2009))
    return float(np.clip(f, 0.55, 1.5))

# ---- rebuild catalog with exposure-normalized pre-2009 severities ----
smap = con.execute(f"""
SELECT DISTINCT state, LEFT(county_fips,2) AS fips
FROM read_parquet('{INT}/claims_county_year.parquet')
""").fetchdf()
a2f = dict(zip(smap.state.astype(str), smap.fips.astype(str).str.zfill(2)))
ev = con.execute(f"SELECT * FROM read_parquet('{INT}/event_state_paid.parquet')").fetchdf()
ev["state"] = ev["state"].astype(str).map(a2f)
ev = ev.dropna(subset=["state"])
ev["year"] = ev.year.astype(int)
states = sorted(set(ev.state))
S = len(states)

catalog_main = []   # CPI-only (as-if)
catalog_exp = []    # exposure-normalized pre-2009
for (e, y), g in ev.groupby(["event", "year"]):
    fp = g.set_index("state")["paid_real"].reindex(states).fillna(0.0).values
    catalog_main.append(fp)
    if y < 2009:
        fp2 = fp * np.array([factor(s, y) for s in states])
        catalog_exp.append(fp2)
    else:
        catalog_exp.append(fp)

def sim_metrics(catalog, label):
    n_ev = len(catalog)
    n_events_per_year = con.execute(f"""
    SELECT COUNT(*) n FROM read_parquet('{INT}/event_master.parquet') GROUP BY year
    """).fetchdf()["n"].values
    mu, var = n_events_per_year.mean(), n_events_per_year.var()
    p_nb, r_nb = mu / var, mu**2 / (var - mu)
    bg = con.execute(f"SELECT * FROM read_parquet('{INT}/background_state_year.parquet')").fetchdf()
    bg["state"] = bg["state"].astype(str).map(a2f)
    bg = bg.dropna(subset=["state"])
    bg_emp = {s: bg.loc[bg.state == s, "paid_real"].values if (bg.state == s).any() else np.zeros(1) for s in states}
    # per-state layers
    state_layers = {}
    for i, s in enumerate(states):
        nz = np.array([c[i] for c in catalog]); nz = nz[nz > 0]
        if len(nz) < 5:
            state_layers[s] = None; continue
        att = np.quantile(nz, 0.95)
        state_layers[s] = [(att, att * 1.5, 0.10), (att * 1.5, att * 3.0, 0.2375)]
    FED = [(8e9, 9e9, 0.10), (9e9, 11e9, 0.2375)]
    def xol_ceded(x, layers):
        return sum(c * np.clip(x - a, 0, b - a) for (a, b, c) in layers)
    nat = np.zeros(N); fed_c = np.zeros(N); st_c = np.zeros(N)
    for t in range(N):
        k = int(rng.negative_binomial(r_nb, p_nb))
        sl = 0.0
        for _ in range(k):
            fp = catalog[rng.integers(0, n_ev)]
            sl += fp.sum()
            el = fp.sum()
            if el > 0:
                fed_c[t] += xol_ceded(el, FED)
                for i in range(S):
                    if fp[i] > 0 and state_layers[states[i]] is not None:
                        st_c[t] += xol_ceded(fp[i], state_layers[states[i]])
        for s in states:
            sl += rng.choice(bg_emp[s])
        nat[t] = sl
    def tvar(x, q=0.995):
        th = np.quantile(x, q)
        return x[x >= th].mean()
    el_f, tv_f = fed_c.mean(), tvar(fed_c, 0.995)
    el_s, tv_s = st_c.mean(), tvar(st_c, 0.995)
    return dict(label=label,
                mean=float(nat.mean()), var995=float(np.quantile(nat, 0.995)),
                tvar995=float(tvar(nat, 0.995)),
                fed_el=float(el_f), state_el=float(el_s),
                coc5_ratio=float((el_s + 0.05 * (tv_s - el_s)) / max(el_f + 0.05 * (tv_f - el_f), 1e-9)))

out = dict(main=sim_metrics(catalog_main, "CPI-only (as-if 2024 exposure)"),
           expnorm=sim_metrics(catalog_exp, "Exposure-normalized (TIV trend extrapolated)"))
for k, v in out.items():
    print(f"\n{k}: mean ${v['mean']/1e9:.1f}B | VaR99.5 ${v['var995']/1e9:.1f}B | "
          f"TVaR99.5 ${v['tvar995']/1e9:.1f}B | state XoL ratio (r=5%) {v['coc5_ratio']:.2f}x")

with open(f"{RES}/exposure_norm_metrics.json", "w") as f:
    json.dump(out, f, indent=2)
print(f"\nsaved {RES}/exposure_norm_metrics.json")
print("DONE")
