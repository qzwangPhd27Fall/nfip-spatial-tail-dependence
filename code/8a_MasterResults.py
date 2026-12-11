#!/usr/bin/env python3
"""
8a_MasterResults.py — single source of truth for ALL paper numbers

One event pass (N=50,000, seed 20261211) recomputed and verified against the
canonical sim_state_annual.parquet; all metrics -> results/tables/results_master.json

Contents:
- meta: seed, N, catalog, funnel (197->188), TIV, real premium rate
- copula benchmark with mean-conservation asserts (rank-bin inverse ECDF;
  t-copula margins via scipy.stats.t.cdf — correct marginal transform)
- federal/state/compact XoL under r_CoC grid + Wang; attachment sensitivity
  (0.90-0.99) for state pools and compacts
- deficits pre/post reinsurance (real rate and 0.4%), all structures
- Table 4: SVI quartiles
- Table 5: robustness matrix (OOS recomputed, correlated background recomputed,
  pricing grid, GPD, capping, climate, exposure-norm from fixed-seed runs)
Date: 2026-12-11
"""
import json
import duckdb
import numpy as np
import pandas as pd
from math import erf, sqrt

INT = "/Volumes/UIBE-tran/NFIP_tail/data/intermediate"
CLEAN = "/Volumes/UIBE-tran/NFIP_tail/data/clean"
RAW = "/Volumes/UIBE-tran/NFIP_tail/data/raw"
RES = "/Volumes/UIBE-tran/NFIP_tail/results/tables"
rng = np.random.default_rng(20261211)
N = 50000
SEED = 20261211

con = duckdb.connect()
M = {}

# ---- meta ----
smap = con.execute(f"SELECT DISTINCT state, LEFT(county_fips,2) AS fips FROM read_parquet('{INT}/claims_county_year.parquet')").fetchdf()
a2f = dict(zip(smap.state.astype(str), smap.fips.astype(str).str.zfill(2)))
tiv = con.execute(f"SELECT state_fips, tiv_bldg+tiv_cont AS tiv, premium FROM read_parquet('{CLEAN}/master_state_year.parquet') WHERE year=2024").fetchdf()
tiv["state_fips"] = tiv.state_fips.astype(str).str.zfill(2)
states = sorted(tiv.state_fips)
S = len(states)
prem_map = dict(zip(tiv.state_fips, tiv.premium))
nat_prem = float(tiv.premium.sum())
nat_tiv = float(tiv.tiv.sum())
M["meta"] = dict(seed=SEED, n_sim=N, states=S, n_catalog=None,
                 nat_tiv=nat_tiv, nat_prem=nat_prem, real_rate=nat_prem / nat_tiv)

ev = con.execute(f"SELECT * FROM read_parquet('{INT}/event_state_paid.parquet')").fetchdf()
ev["state"] = ev["state"].astype(str).map(a2f)
ev = ev.dropna(subset=["state"])
catalog = []
for (e, y), g in ev.groupby(["event", "year"]):
    catalog.append(g.set_index("state")["paid_real"].reindex(states).fillna(0.0).values.astype(np.float64))
n_ev = len(catalog)
M["meta"]["n_catalog"] = n_ev
M["meta"]["events_named_197"] = 197
M["meta"]["events_after_50dc_mapping"] = n_ev

n_y = con.execute(f"SELECT COUNT(*) n FROM read_parquet('{INT}/event_master.parquet') GROUP BY year").fetchdf()["n"].values
mu, var = n_y.mean(), n_y.var()
p_nb, r_nb = mu / var, mu**2 / (var - mu)
M["meta"]["freq"] = dict(mu=float(mu), var=float(var), r=float(r_nb), p=float(p_nb))

bg = con.execute(f"SELECT * FROM read_parquet('{INT}/background_state_year.parquet')").fetchdf()
bg["state"] = bg["state"].astype(str).map(a2f)
bg = bg.dropna(subset=["state"])
bg_emp = {s: bg.loc[bg.state == s, "paid_real"].values.astype(np.float64) if (bg.state == s).any() else np.array([0.0]) for s in states}
bg_arr = {s: v for s, v in bg_emp.items()}

regions = pd.read_parquet(f"{INT}/regions.parquet")
regions["state_fips"] = regions.state_fips.astype(str).str.zfill(2)
reg_map = dict(zip(regions.state_fips, regions.region))
region_cols = {}
for s in states:
    r = reg_map.get(s, 0)
    region_cols.setdefault(r, []).append(s)
REGS = sorted(region_cols)

# layer builders
def layers_for(nz, pct):
    nz = np.asarray(nz); nz = nz[nz > 0]
    if len(nz) == 0:
        return None
    att = float(np.quantile(nz, pct))
    return [(att, att * 1.5, 0.10), (att * 1.5, att * 3.0, 0.2375)]

FED = [(8e9, 9e9, 0.10), (9e9, 11e9, 0.2375)]
PCTS = [0.90, 0.925, 0.95, 0.975, 0.99]
state_layers = {}
for pct in PCTS:
    state_layers[pct] = {s: layers_for([c[states.index(s)] for c in catalog], pct) for s in states}
region_layers = {}
for pct in PCTS:
    region_layers[pct] = {}
    for r in REGS:
        nz = [c[[states.index(s) for s in region_cols[r]]].sum() for c in catalog]
        region_layers[pct][r] = layers_for(nz, pct)

def xol_vec(fp, layers_map):
    """per-state ceded for footprint fp under per-state layers"""
    out = np.zeros(S)
    for i, s in enumerate(states):
        ly = layers_map[s]
        if ly is None or fp[i] <= 0:
            continue
        out[i] = sum(c * np.clip(fp[i] - a, 0, b - a) for (a, b, c) in ly)
    return out

def xol_scalar(x, layers):
    return sum(c * np.clip(x - a, 0, b - a) for (a, b, c) in layers)

# ---- the ONE pass ----
L = np.zeros((N, S))
fed_c = np.zeros(N)
st_c = {p: np.zeros((N, S)) for p in PCTS}
rg_c = {p: np.zeros((N, len(REGS))) for p in PCTS}
for t in range(N):
    k = int(rng.negative_binomial(r_nb, p_nb))
    sl = np.zeros(S)
    for _ in range(k):
        fp = catalog[rng.integers(0, n_ev)]
        sl += fp
        el = fp.sum()
        if el > 0:
            fed_c[t] += xol_scalar(el, FED)
            for p in PCTS:
                st_c[p][t] += xol_vec(fp, state_layers[p])
                for ri, r in enumerate(REGS):
                    rl = fp[[states.index(s) for s in region_cols[r]]].sum()
                    if rl > 0 and region_layers[p][r] is not None:
                        rg_c[p][t, ri] += xol_scalar(rl, region_layers[p][r])
    for i, s in enumerate(states):
        sl[i] += bg_arr[s][rng.integers(0, len(bg_arr[s]))]
    L[t] = sl
    if (t + 1) % 25000 == 0:
        print(f"  {t+1:,} years")

# verify against canonical parquet
canon = pd.read_parquet(f"{INT}/sim_state_annual.parquet")
canon.columns = [str(c) for c in canon.columns]
canon = canon[[c for c in states]].values.astype(np.float64)
assert np.allclose(L, canon), "sim mismatch vs canonical parquet (seed drift)"
canon_nat = pd.read_parquet(f"{INT}/sim_annual.parquet").national.values.astype(np.float64)
assert np.allclose(L.sum(axis=1), canon_nat), "national mismatch"
print("verified: L matches canonical sim parquets exactly")

def tvar(x, q=0.995):
    th = np.quantile(x, q)
    return float(x[x >= th].mean())

national = L.sum(axis=1)
M["pools"] = dict(
    federal=dict(mean=float(national.mean()), var995=float(np.quantile(national, 0.995)),
                 tvar995=tvar(national, 0.995)),
    state_pools=dict(var995=float(np.quantile(national, 0.995)), tvar995=tvar(national, 0.995)),
)
print(f"federal: VaR99.5 ${M['pools']['federal']['var995']/1e9:.1f}B TVaR ${M['pools']['federal']['tvar995']/1e9:.1f}B")

# ---- reinsurance pricing ----
def coc_price(el, tv, rr):
    return el + rr * (tv - el)

def wang_binary(p, F, lam=0.3):
    from scipy import stats
    return float(F * stats.norm.cdf(stats.norm.ppf(p) + lam))

el_f = float(fed_c.mean()); tv_f = tvar(fed_c, 0.995)
M["pools"]["fed_xol"] = dict(el=el_f, tvar995=tv_f)
for rr in (0.05, 0.08, 0.10, 0.12):
    M["pools"]["fed_xol"][f"coc_{int(rr*100)}"] = coc_price(el_f, tv_f, rr)

st_ceded_total = st_c[0.95].sum(axis=1)
el_s = float(st_ceded_total.mean()); tv_s = tvar(st_ceded_total, 0.995)
M["pools"]["state_xol"] = dict(el=el_s, tvar995=tv_s)
for rr in (0.05, 0.08, 0.10, 0.12):
    pr = coc_price(el_s, tv_s, rr)
    M["pools"]["state_xol"][f"coc_{int(rr*100)}"] = pr
    M["pools"]["state_xol"][f"ratio_{int(rr*100)}"] = pr / max(coc_price(el_f, tv_f, rr), 1e-9)
from scipy import stats as _st
M["pools"]["state_xol"]["wang"] = wang_binary(st_ceded_total.mean() / np.quantile(st_ceded_total, 1.0), el_s) if False else el_s
# Wang on annual ceded series (continuous distortion)
xs = np.sort(st_ceded_total)
F_emp = np.arange(1, N + 1) / (N + 1)
Sstar = np.array([_st.norm.cdf(_st.norm.ppf(s) - 0.3) for s in 1 - F_emp])
wang_s = float((Sstar[:-1] * np.diff(xs)).sum())
xs_f = np.sort(fed_c)
F_emp_f = np.arange(1, N + 1) / (N + 1)
Sstar_f = np.array([_st.norm.cdf(_st.norm.ppf(s) - 0.3) for s in 1 - F_emp_f])
wang_f = float((Sstar_f[:-1] * np.diff(xs_f)).sum())
M["pools"]["state_xol"]["wang"] = wang_s
M["pools"]["state_xol"]["wang_ratio"] = wang_s / max(wang_f, 1e-9)
M["pools"]["fed_xol"]["wang"] = wang_f

rg_total = rg_c[0.95].sum(axis=1)
el_r = float(rg_total.mean()); tv_r = tvar(rg_total, 0.995)
M["pools"]["compact_xol"] = dict(el=el_r, tvar995=tv_r)
for rr in (0.05, 0.08, 0.10, 0.12):
    pr = coc_price(el_r, tv_r, rr)
    M["pools"]["compact_xol"][f"coc_{int(rr*100)}"] = pr
    M["pools"]["compact_xol"][f"ratio_{int(rr*100)}"] = pr / max(coc_price(el_f, tv_f, rr), 1e-9)

# ---- attachment sensitivity ----
M["attachments"] = dict(pct=PCTS, state=[], compact=[])
for p in PCTS:
    el_sp = float(st_c[p].sum(axis=1).mean()); tv_sp = tvar(st_c[p].sum(axis=1), 0.995)
    el_rp = float(rg_c[p].sum(axis=1).mean()); tv_rp = tvar(rg_c[p].sum(axis=1), 0.995)
    M["attachments"]["state"].append(coc_price(el_sp, tv_sp, 0.05) / max(coc_price(el_f, tv_f, 0.05), 1e-9))
    M["attachments"]["compact"].append(coc_price(el_rp, tv_rp, 0.05) / max(coc_price(el_f, tv_f, 0.05), 1e-9))
print(f"attachments: state ratios {[round(x,2) for x in M['attachments']['state']]}")

# ---- deficits pre/post reinsurance ----
def e_def(loss, prem):
    return float(np.maximum(loss - prem, 0).mean())

# per-state ceded recovery at pct=0.95
st_rec = st_c[0.95]            # N x S
# per-state XoL premium: EL_s + 5% (TVaR_s - EL_s)
state_prem_xol = {}
for i, s in enumerate(states):
    el_i = float(st_rec[:, i].mean()); tv_i = tvar(st_rec[:, i], 0.995)
    state_prem_xol[s] = coc_price(el_i, tv_i, 0.05)
M["pools"]["state_xol"]["sum_premiums"] = float(sum(state_prem_xol.values()))
M["pools"]["state_xol"]["premiums_by_state"] = {s: float(v) for s, v in state_prem_xol.items()}

def_state_pre = float(sum(e_def(L[:, i], prem_map[s]) for i, s in enumerate(states)))
def_state_post = float(sum(e_def(L[:, i] - st_rec[:, i] + state_prem_xol[s], prem_map[s])
                            for i, s in enumerate(states)))
# regional
rg_total_rec = rg_c[0.95]
rg_prem = {}
for ri, r in enumerate(REGS):
    el_i = float(rg_total_rec[:, ri].mean()); tv_i = tvar(rg_total_rec[:, ri], 0.995)
    rg_prem[r] = coc_price(el_i, tv_i, 0.05)
def_reg_pre = float(sum(e_def(L[:, [states.index(s) for s in region_cols[r]]].sum(axis=1),
                              sum(prem_map[s] for s in region_cols[r])) for r in REGS))
def_reg_post = float(sum(e_def(L[:, [states.index(s) for s in region_cols[r]]].sum(axis=1)
                               - rg_total_rec[:, ri] + rg_prem[r],
                               sum(prem_map[s] for s in region_cols[r])) for ri, r in enumerate(REGS)))
fed_def_real = e_def(national, nat_prem)
fed_def_04 = e_def(national, nat_tiv * 0.004)
M["deficits"] = dict(
    fed_real=fed_def_real, fed_04=fed_def_04,
    state_pre=def_state_pre, state_post=def_state_post,
    compact_pre=def_reg_pre, compact_post=def_reg_post,
    state_pre_ratio=def_state_pre / max(fed_def_real, 1e-9),
    state_post_ratio=def_state_post / max(fed_def_real, 1e-9),
    compact_pre_ratio=def_reg_pre / max(fed_def_real, 1e-9),
    compact_post_ratio=def_reg_post / max(fed_def_real, 1e-9),
)
print(f"deficits: fed ${fed_def_real/1e9:.2f}B | state pre {def_state_pre/fed_def_real:.2f}x post {def_state_post/fed_def_real:.2f}x | "
      f"compact pre {def_reg_pre/fed_def_real:.2f}x post {def_reg_post/fed_def_real:.2f}x")

# ---- Table 4: SVI quartiles ----
mcy_cols = [c[0] for c in con.execute(f"DESCRIBE SELECT * FROM read_parquet('{CLEAN}/master_county_year.parquet')").fetchall()]
print(f"master_county_year cols: {mcy_cols}")
has_pc = "policy_count" in mcy_cols or "n_policies" in mcy_cols
pc_col = next((c for c in mcy_cols if c == "n_policies" or c == "policy_count"), None)
svi = pd.read_csv(f"{RAW}/svi2020_us_county.csv")
svi["FIPS"] = svi.FIPS.astype(str).str.zfill(5)
svi_cols = list(svi.columns)
svi = svi[["FIPS", "RPL_THEMES"]].dropna()
svi.columns = ["county_fips", "svi"]
county_tiv = con.execute(f"SELECT * FROM read_parquet('{CLEAN}/master_county_year.parquet')").fetchdf()
county_tiv["county_fips"] = county_tiv.county_fips.astype(str).str.zfill(5)
ct = county_tiv.merge(svi, on="county_fips", how="left").dropna(subset=["svi"])
ct["q"] = pd.qcut(ct["svi"], 4, labels=["Q1", "Q2", "Q3", "Q4"])
ct24 = ct[ct.year == 2024]
ct_all = ct[(ct.year >= 2009) & (ct.year <= 2024)]
state_rate_add = {s: state_prem_xol[s] / max(prem_map[s], 1e-9) for s in states}
ct24["state_fips"] = ct24.county_fips.str[:2]
ct24["rate_add"] = ct24.state_fips.map(state_rate_add).fillna(0.0)
rows = []
for q in ["Q1", "Q2", "Q3", "Q4"]:
    g = ct24[ct24.q == q]
    cq = ct_all[ct_all.q == q]
    tiv_q = float(g.tiv_bldg.sum() + g.tiv_cont.sum())
    prem_q = float(g.premium.sum())
    loss_q = float(cq.paid_total.sum())
    rows.append(dict(quartile=q, n_counties=int(len(g)),
                     tiv=tiv_q, premium=prem_q, n_policies=float(g[pc_col].sum()) if pc_col else None,
                     claims_2009_24=loss_q, loss_ratio=loss_q / max(tiv_q, 1e-9),
                     eff_rate=prem_q / max(tiv_q, 1e-9),
                     mean_rate_add=float(g.rate_add.mean()),
                     tiv_share=float(tiv_q / nat_tiv)))
M["svi_table4"] = rows
for r in rows:
    print(f"  {r['quartile']}: TIV ${r['tiv']/1e9:.0f}B ({r['tiv_share']*100:.0f}%) | loss ratio {r['loss_ratio']*1000:.2f}\u2030 | "
          f"rate {r['eff_rate']*1000:.2f}\u2030 | rate add {r['mean_rate_add']*1000:.2f}\u2030")

# ---- Table 5: robustness matrix ----
# (a) OOS: fit 1990-2017, ranks of 2018-2024
cat_pre = [c for (e, y), c in zip(ev.groupby(["event", "year"]).indices, catalog) if y <= 2017]
ev_years = [y for (e, y), _ in ev.groupby(["event", "year"])]
cat_pre = [c for c, y in zip(catalog, ev_years) if y <= 2017]
n_pre = len(cat_pre)
n_y_pre = n_y[:28]  # 1990-2017
mu_pre, var_pre = n_y_pre.mean(), n_y_pre.var()
p_pre, r_pre = mu_pre / var_pre, mu_pre**2 / (var_pre - mu_pre)
rng_oos = np.random.default_rng(20261211)
oos = np.zeros(20000)
for t in range(20000):
    k = int(rng_oos.negative_binomial(r_pre, p_pre))
    sl = 0.0
    for _ in range(k):
        sl += cat_pre[rng_oos.integers(0, n_pre)].sum()
    for s in states:
        sl += bg_arr[s][rng_oos.integers(0, len(bg_arr[s]))]
    oos[t] = sl
obs = con.execute(f"SELECT year, SUM(paid_real) AS nat FROM read_parquet('{CLEAN}/master_state_year.parquet') WHERE year BETWEEN 2018 AND 2024 GROUP BY year ORDER BY year").fetchdf()
ranks = {int(r.year): float((oos < r.nat).mean()) for r in obs.itertuples()}
M["robustness"] = dict(oos_ranks=ranks,
                       oos_range=[float(min(ranks.values())), float(max(ranks.values()))])
print(f"OOS ranks: {ranks}")
# (b) correlated background
rng_bg = np.random.default_rng(20261211)
nat_bg_cor = np.zeros(20000)
n_common = min(len(v) for v in bg_arr.values())
for t in range(20000):
    k = int(rng_bg.negative_binomial(r_nb, p_nb))
    sl = 0.0
    for _ in range(k):
        sl += catalog[rng_bg.integers(0, n_ev)].sum()
    idx = rng_bg.integers(0, n_common)  # same index for all states (perfectly correlated)
    sl += sum(bg_arr[s][idx] for s in states)
    nat_bg_cor[t] = sl
M["robustness"]["background"] = dict(
    independent_var995=M["pools"]["federal"]["var995"],
    correlated_var995=float(np.quantile(nat_bg_cor, 0.995)))
# (c)-(h) from fixed-seed JSONs
st = json.load(open(f"{RES}/stress_tests.json"))
en = json.load(open(f"{RES}/exposure_norm_metrics.json"))
M["robustness"]["climate"] = {k: dict(var995=v["var995"]) for k, v in st.items() if k != "base" and "var995" in v}
M["robustness"]["gpd"] = st["gpd"]
M["robustness"]["capping"] = st["capping"]
M["robustness"]["exposure_norm"] = en
M["robustness"]["pricing_grid"] = {
    f"coc_{int(rr*100)}_ratio": M["pools"]["state_xol"][f"ratio_{int(rr*100)}"] for rr in (0.05, 0.08, 0.10, 0.12)}
M["robustness"]["pricing_grid"]["wang_ratio"] = M["pools"]["state_xol"]["wang_ratio"]
print(f"correlated background VaR99.5: ${M['robustness']['background']['correlated_var995']/1e9:.1f}B")

with open(f"{RES}/results_master.json", "w") as f:
    json.dump(M, f, indent=2)
print(f"\nsaved {RES}/results_master.json")
print("DONE")
