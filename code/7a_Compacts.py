#!/usr/bin/env python3
"""
7a_Compacts.py — Regional compacts (structure D).

1. Cluster 51 states into K regions via greedy agglomerative merging on the
   event co-occurrence matrix (single-linkage on joint-event share).
2. Simulate regional pools from the N=50k state-loss draws (3c output).
3. Per-region XoL (attachment = 95th pct of region's catalog event losses,
   cession mirrors FEMA 2024) -> cost vs federal -> penalty ratio.
4. Expected deficits with REAL state premiums vs federal.

Outputs:
- data/intermediate/regions.parquet (state -> region)
- results/tables/compacts_metrics.json
Date: 2026-12-11
"""
import json
import duckdb
import numpy as np
import pandas as pd

INT = "/Volumes/UIBE-tran/NFIP_tail/data/intermediate"
CLEAN = "/Volumes/UIBE-tran/NFIP_tail/data/clean"
RES = "/Volumes/UIBE-tran/NFIP_tail/results/tables"
con = duckdb.connect()

coo = pd.read_csv(f"{INT}/state_cooccurrence.csv")
coo["state_a"] = coo.state_a.astype(str).str.zfill(2)
coo["state_b"] = coo.state_b.astype(str).str.zfill(2)
states = sorted(set(coo.state_a) | set(coo.state_b))
S = len(states)
A = np.zeros((S, S))
idx = {s: i for i, s in enumerate(states)}
for r in coo.itertuples():
    i, j = idx[r.state_a], idx[r.state_b]
    A[i, j] = A[j, i] = r.share
print(f"co-occurrence matrix: {S} states")

# ---- k-means on event-footprint vectors (Lloyd, pure numpy, multi-restart) ----
evf = con.execute(f"SELECT event, year, state, paid_real FROM read_parquet('{INT}/event_state_paid.parquet')").fetchdf()
smap = con.execute(f"""
SELECT DISTINCT state, LEFT(county_fips,2) AS fips
FROM read_parquet('{INT}/claims_county_year.parquet')
""").fetchdf()
a2f = dict(zip(smap.state.astype(str), smap.fips.astype(str).str.zfill(2)))
evf["state"] = evf["state"].astype(str).map(a2f)
evf = evf.dropna(subset=["state"])
ev_ids = sorted(evf.groupby(["event", "year"]).indices)
ev_id_map = {e: i for i, e in enumerate(ev_ids)}
E = len(ev_ids)
F = np.zeros((S, E))
for (e, y), g in evf.groupby(["event", "year"]):
    j = ev_id_map[(e, y)]
    for s, p in zip(g.state, g.paid_real):
        if s in idx:
            F[idx[s], j] = p
F01 = (F > 0).astype(float)
norms = np.linalg.norm(F01, axis=1, keepdims=True)
F01n = F01 / np.maximum(norms, 1e-9)

def kmeans(X, K, n_restart=10, n_iter=50, seed0=7):
    rngk = np.random.default_rng(seed0)
    best = None
    for _ in range(n_restart):
        centers = X[rngk.choice(len(X), K, replace=False)]
        for _ in range(n_iter):
            d = ((X[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
            lab = d.argmin(axis=1)
            new = np.array([X[lab == k].mean(axis=0) if (lab == k).any() else X[rngk.integers(len(X))] for k in range(K)])
            if np.allclose(new, centers):
                break
            centers = new
        d = ((X[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
        obj = d.min(axis=1).sum()
        if best is None or obj < best[0]:
            best = (obj, centers, d.argmin(axis=1))
    return best[2]

K = 6
labels = kmeans(F01n, K)
region_of = {states[i]: int(labels[i]) for i in range(S)}
print(f"\nregions ({K}):")
for rid in range(K):
    mem = sorted(s for s, r in region_of.items() if r == rid)
    print(f"  R{rid}: {len(mem)} states -> {', '.join(mem)}")

pd.DataFrame([dict(state_fips=s, region=region_of[s]) for s in states]).to_parquet(f"{INT}/regions.parquet")

# ---- simulate region pools from 3c draws ----
L = pd.read_parquet(f"{INT}/sim_state_annual.parquet")
L.columns = [str(c) for c in L.columns]
# assign states missing from co-occurrence matrix to the largest region
from collections import Counter
biggest_rid = Counter(region_of.values()).most_common(1)[0][0]
for c in L.columns:
    if c not in region_of:
        region_of[c] = biggest_rid
regions = sorted(set(region_of.values()))
all_states = sorted(L.columns)
region_cols = {r: [s for s in all_states if region_of[s] == r] for r in regions}
Lr = pd.DataFrame({r: L[[c for c in region_cols[r] if c in L.columns]].sum(axis=1).values
                   for r in regions})
national = L.sum(axis=1).values

# premiums
tiv = con.execute(f"""
SELECT state_fips, tiv_bldg+tiv_cont AS tiv_total, premium
FROM read_parquet('{CLEAN}/master_state_year.parquet') WHERE year=2024
""").fetchdf()
tiv["state_fips"] = tiv.state_fips.astype(str)
prem_map = dict(zip(tiv.state_fips, tiv.premium))
tiv_map = dict(zip(tiv.state_fips, tiv.tiv_total))
nat_prem = float(tiv.premium.sum())

# catalog for region XoL attachments
smap = con.execute(f"""
SELECT DISTINCT state, LEFT(county_fips,2) AS fips
FROM read_parquet('{INT}/claims_county_year.parquet')
""").fetchdf()
a2f = dict(zip(smap.state, smap.fips))
ev = con.execute(f"SELECT * FROM read_parquet('{INT}/event_state_paid.parquet')").fetchdf()
ev["state"] = ev["state"].map(a2f)
ev = ev.dropna(subset=["state"])
catalog = []
for (e, y), g in ev.groupby(["event", "year"]):
    fp = g.set_index("state")["paid_real"].reindex(states).fillna(0.0).values
    catalog.append(fp)
catalog = np.array([c for c in catalog])

def xol_ceded(loss, layers):
    return sum(c * np.clip(loss - a, 0, b - a) for (a, b, c) in layers)

FED = [(8e9, 9e9, 0.10), (9e9, 11e9, 0.2375)]

# region event losses + layers
region_event_loss = {r: catalog[:, [states.index(s) for s in region_cols[r] if s in states]].sum(axis=1) for r in regions}
region_layers = {}
for r in regions:
    nz = region_event_loss[r]; nz = nz[nz > 0]
    if len(nz) == 0:
        region_layers[r] = None
    else:
        att = np.quantile(nz, 0.95) if len(nz) >= 5 else np.quantile(nz, 0.9)
        region_layers[r] = [(att, att * 1.5, 0.10), (att * 1.5, att * 3.0, 0.2375)]

# ceded per year: reuse event structure via sim? We only have annual region losses, not per-event.
# Approximate per-occurrence ceded by applying layers to the region's event losses from the
# SAME simulated draws: recompute quickly with a lightweight loop.
rng = np.random.default_rng(20261211)
n_events_per_year = con.execute(f"""
SELECT COUNT(*) n FROM read_parquet('{INT}/event_master.parquet') GROUP BY year
""").fetchdf()["n"].values
mu, var = n_events_per_year.mean(), n_events_per_year.var()
p_nb, r_nb = mu / var, mu**2 / (var - mu)
N = len(L)
fed_c = np.zeros(N); reg_c = {r: np.zeros(N) for r in regions}
for t in range(N):
    k = int(rng.negative_binomial(r_nb, p_nb))
    for _ in range(k):
        fp = catalog[rng.integers(0, len(catalog))]
        el = fp.sum()
        if el > 0:
            fed_c[t] += xol_ceded(el, FED)
            for r in regions:
                rl = fp[[states.index(s) for s in region_cols[r] if s in states]].sum()
                if rl > 0 and region_layers[r] is not None:
                    reg_c[r][t] += xol_ceded(rl, region_layers[r])

def tvar(x, q=0.995):
    th = np.quantile(x, q)
    return x[x >= th].mean()

reg_ceded_total = np.sum([reg_c[r] for r in regions], axis=0)
out = {}
out["federal_xol"] = dict(el=float(fed_c.mean()), tvar995=float(tvar(fed_c, 0.995)))
out["regional_xol"] = dict(el=float(reg_ceded_total.mean()), tvar995=float(tvar(reg_ceded_total, 0.995)))
for rr in (0.05, 0.08, 0.10, 0.12):
    fed_p = out["federal_xol"]["el"] + rr * (out["federal_xol"]["tvar995"] - out["federal_xol"]["el"])
    reg_p = out["regional_xol"]["el"] + rr * (out["regional_xol"]["tvar995"] - out["regional_xol"]["el"])
    out.setdefault("coc", {})[str(rr)] = dict(fed=fed_p, regional=reg_p, ratio=reg_p / max(fed_p, 1e-9))
    print(f"  r_CoC={rr:.0%}: regional ${reg_p/1e9:.2f}B vs fed ${fed_p/1e9:.2f}B -> {reg_p/max(fed_p,1e-9):.2f}x")

# deficits with real premiums
def e_deficit(loss, prem):
    return float(np.maximum(loss - prem, 0).mean())

fed_def = e_deficit(national, nat_prem)
reg_def = sum(e_deficit(Lr[r].values, sum(prem_map.get(s, 0) for s in region_cols[r])) for r in regions)
state_def = sum(e_deficit(L[c].values, prem_map.get(c, 0)) for c in L.columns if c in prem_map)
out["deficits"] = dict(fed=fed_def, regional=reg_def, states=state_def,
                       regional_ratio=reg_def / max(fed_def, 1e-9),
                       state_ratio=state_def / max(fed_def, 1e-9))
print(f"\ndeficits (real premiums): fed ${fed_def/1e9:.2f}B | regional ${reg_def/1e9:.2f}B "
      f"({reg_def/max(fed_def,1e-9):.2f}x) | states ${state_def/1e9:.2f}B ({state_def/max(fed_def,1e-9):.2f}x)")

with open(f"{RES}/compacts_metrics.json", "w") as f:
    json.dump(out, f, indent=2)
print(f"\nsaved {RES}/compacts_metrics.json")
print("DONE")
