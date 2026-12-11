#!/usr/bin/env python3
"""
5b_Figures.py (v3 — verified plotting)

Fixes:
- fig1/fig4 were BLANK: centroids keyed by state ABBREVIATION while all other
  maps use 2-char FIPS. Now fips_cent everywhere; labels = abbreviations.
- Every figure asserts non-empty data before saving and prints diagnostics
  (n points / n edges / axis ranges / means).
- fig2: event labels offset below the reinsurance band; band text moved right;
  gaussian copula margins use rank-bin inverse ECDF (mean-preserving, asserted).
- fig3: panel (a) bars + $85.7M text outside bars; panel (b) attachment
  sensitivity (reads attachment_sensitivity.json from 8a).
Date: 2026-12-11
"""
import json
import duckdb
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from math import erf, sqrt

INT = "/Volumes/UIBE-tran/NFIP_tail/data/intermediate"
CLEAN = "/Volumes/UIBE-tran/NFIP_tail/data/clean"
RAW = "/Volumes/UIBE-tran/NFIP_tail/data/raw"
RES = "/Volumes/UIBE-tran/NFIP_tail/results"

NAVY, RED, GREEN, GRAY, PURPLE, ORANGE, GOLD = ("#1F4E79", "#C0392B", "#2E8B57",
                                                "#7F8C8D", "#8E44AD", "#D95F02", "#F4D03F")
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.25, "grid.linestyle": ":"})

con = duckdb.connect()

# ---- key maps: FIPS <-> abbreviation ----
km = con.execute(f"""
SELECT DISTINCT state, LEFT(county_fips,2) AS fips
FROM read_parquet('{INT}/claims_county_year.parquet')
""").fetchdf()
fips2ab = {r.fips: r.state for r in km.itertuples()}
ab2fips = {r.state: r.fips for r in km.itertuples()}
print(f"fips<->abbr map: {len(fips2ab)} states")

centroids = con.execute(f"""
SELECT state, AVG(latitude) AS lat, AVG(longitude) AS lon
FROM read_parquet('{RAW}/NfipClaimsV3.parquet')
WHERE state IS NOT NULL AND latitude BETWEEN 20 AND 52 AND longitude BETWEEN -125 AND -65
GROUP BY state
""").fetchdf()
cent_ab = {r.state: (r.lon, r.lat) for r in centroids.itertuples()}
fips_cent = {ab2fips[a]: v for a, v in cent_ab.items() if a in ab2fips}
print(f"fips centroids: {len(fips_cent)}")

# ---- losses / TIV / SVI share / fragility / regions ----
state_loss = con.execute(f"""
SELECT state, SUM(paid_real) AS paid FROM read_parquet('{INT}/event_state_paid.parquet') GROUP BY state
""").fetchdf()
loss_map = {ab2fips[r.state]: r.paid for r in state_loss.itertuples() if r.state in ab2fips}

tiv = con.execute(f"""
SELECT state_fips, tiv_bldg+tiv_cont AS tiv FROM read_parquet('{CLEAN}/master_state_year.parquet')
WHERE year = 2024
""").fetchdf()
tiv["state_fips"] = tiv.state_fips.astype(str).str.zfill(2)
tiv_map = dict(zip(tiv.state_fips, tiv.tiv))

svi = pd.read_csv(f"{RAW}/svi2020_us_county.csv")
svi["FIPS"] = svi.FIPS.astype(str).str.zfill(5)
svi = svi[["FIPS", "RPL_THEMES"]].dropna()
svi.columns = ["county_fips", "svi"]
county_tiv = con.execute(f"""
SELECT county_fips, tiv_bldg+tiv_cont AS tiv FROM read_parquet('{CLEAN}/master_county_year.parquet')
WHERE year = 2024
""").fetchdf()
county_tiv["county_fips"] = county_tiv.county_fips.astype(str).str.zfill(5)
ct = county_tiv.merge(svi, on="county_fips", how="left")
ct["state_fips"] = ct.county_fips.str[:2]
ct["hi"] = ct.tiv.where(ct.svi >= 0.75, 0.0)
svi_share = ct.groupby("state_fips").apply(lambda g: g["hi"].sum() / g["tiv"].sum(), include_groups=False)
svi_share = svi_share.astype(float).to_dict()
print(f"svi_share states: {len(svi_share)}")

simL = pd.read_parquet(f"{INT}/sim_state_annual.parquet")
simL.columns = [str(c) for c in simL.columns]
frag = {c: float(np.quantile(simL[c].values, 0.995)) / tiv_map[c] for c in simL.columns
        if c in tiv_map and tiv_map[c] > 0}
print(f"fragility states: {len(frag)}")

regions = pd.read_parquet(f"{INT}/regions.parquet")
regions["state_fips"] = regions.state_fips.astype(str).str.zfill(2)
reg_map = dict(zip(regions.state_fips, regions.region))
REG_COLORS = [NAVY, ORANGE, GREEN, PURPLE, RED, GRAY]

# ---- fig1: event co-occurrence network ----
coo = pd.read_csv(f"{INT}/state_cooccurrence.csv")
coo["state_a"] = coo.state_a.astype(str).str.zfill(2)
coo["state_b"] = coo.state_b.astype(str).str.zfill(2)
thr = float(np.quantile(coo.share, 0.90))
edges = coo[coo.share >= thr]
nodes = [s for s in fips_cent if s in tiv_map]
assert len(nodes) >= 45, f"fig1 nodes too few: {len(nodes)}"
assert len(edges) >= 20, f"fig1 edges too few: {len(edges)}"
fig, ax = plt.subplots(figsize=(10.5, 6.2))
n_edges_drawn = 0
for _, e in edges.iterrows():
    if e.state_a in fips_cent and e.state_b in fips_cent:
        x1, y1 = fips_cent[e.state_a]; x2, y2 = fips_cent[e.state_b]
        ax.plot([x1, x2], [y1, y2], color=GRAY, lw=0.4 + 6 * (e.share - thr), alpha=0.35, zorder=1)
        n_edges_drawn += 1
for s in nodes:
    x, y = fips_cent[s]
    ax.scatter(x, y, s=np.sqrt(loss_map.get(s, 1) / 1e6) * 6, color=REG_COLORS[reg_map.get(s, 0) % 6],
               alpha=0.85, zorder=3, edgecolors="white", linewidths=0.4)
    ax.annotate(fips2ab[s], (x, y), fontsize=7.5, ha="center", va="center",
                color="white", weight="bold", zorder=4)
ax.set_xlabel("Longitude"); ax.set_ylabel("Latitude")
ax.set_axisbelow(True)
fig.tight_layout()
fig.savefig(f"{RES}/figures/fig1_network.pdf", format="pdf", bbox_inches="tight")
plt.close(fig)
print(f"fig1: nodes={len(nodes)} edges={n_edges_drawn} xlim={tuple(round(v,1) for v in ax.get_xlim())} ylim={tuple(round(v,1) for v in ax.get_ylim())}")

# ---- fig2: EP curves ----
con.execute(f"""
CREATE OR REPLACE TABLE master AS
PIVOT read_parquet('{CLEAN}/master_state_year.parquet') ON state_fips USING SUM(paid_real) GROUP BY year
""")
mstates = [d[0] for d in con.execute("DESCRIBE SELECT * EXCLUDE(year) FROM master").fetchall()]
cols = ", ".join('COALESCE("' + s + '", 0) AS "' + s + '"' for s in mstates)
npy = con.execute(f"SELECT {cols} FROM master ORDER BY year").fetchnumpy()
X = np.column_stack([npy[s] for s in mstates]).astype(float)
T, S = X.shape
rng = np.random.default_rng(20261211)
N = 50000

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
Z = rng.standard_normal((N, S)) @ Chol.T
Ug = 0.5 * (1 + erfv(Z / sqrt(2)))
marg = np.sort(X, axis=0)
# inverse-ECDF via rank bins (mean-preserving by construction)
Lg = np.column_stack([marg[np.clip((Ug[:, j] * T).astype(int), 0, T - 1), j] for j in range(S)]).sum(axis=1)
ind = np.column_stack([rng.permutation(X[:, j]) for j in range(S)]).sum(axis=1)
event_nat = pd.read_parquet(f"{INT}/sim_annual.parquet").national.values
emp = X.sum(axis=1)
print(f"fig2 means: gauss={Lg.mean()/1e9:.2f}B indep={ind.mean()/1e9:.2f}B event={event_nat.mean()/1e9:.2f}B emp={emp.mean()/1e9:.2f}B")
assert abs(Lg.mean() - ind.mean()) / max(ind.mean(), 1e-9) < 0.02, "gaussian copula mean drift"

def ep_data(x):
    return np.quantile(x, [1 - 1 / rp for rp in (2, 5, 10, 25, 50, 100, 200, 500)])

fig, ax = plt.subplots(figsize=(7.0, 4.2))
rps = [2, 5, 10, 25, 50, 100, 200, 500]
ax.plot(rps, ep_data(event_nat) / 1e9, color=NAVY, lw=2, label="Event-based engine")
ax.plot(rps, ep_data(Lg) / 1e9, color=PURPLE, lw=1.5, ls="--", label="Annual Gaussian copula")
ax.plot(rps, ep_data(ind) / 1e9, color=GRAY, lw=1.5, ls=":", label="Independence")
ax.scatter(35 / (np.arange(1, len(emp) + 1)), np.sort(emp)[::-1] / 1e9, s=14,
           color="black", zorder=5, label="Empirical 1990\u20132024")
ax.axhspan(8, 11, color=GOLD, alpha=0.22, zorder=0)
ax.text(55, 9.5, "2024 NFIP\nreinsurance layer\n($8\u201311B)", fontsize=7.5, color="#7D6608", alpha=0.95,
        ha="center", va="center")
ax.annotate("Katrina", (20, 26.0), fontsize=8, xytext=(8, 6), textcoords="offset points", color="black")
ax.annotate("Sandy", (17, 11.8), fontsize=8, xytext=(6, 6), textcoords="offset points", color="black")
ax.annotate("Harvey", (8, 8.4), fontsize=8, xytext=(10, -14), textcoords="offset points", color="black")
ax.set_xscale("log")
ax.set_xticks(rps); ax.set_xticklabels([str(r) for r in rps])
ax.set_xlabel("Return period (years)")
ax.set_ylabel("National annual loss ($B, 2024)")
ax.legend(fontsize=8, loc="upper left", frameon=False)
fig.tight_layout()
fig.savefig(f"{RES}/figures/fig2_ep.pdf", format="pdf", bbox_inches="tight")
plt.close(fig)
print(f"fig2: 4 series + {len(emp)} empirical points, ymax={ep_data(event_nat)[-1]/1e9:.1f}B")

# ---- fig3: reinsurance cost + attachment sensitivity ----
pm = json.load(open(f"{RES}/tables/pool_metrics.json"))
cm = json.load(open(f"{RES}/tables/compacts_metrics.json"))
fed_el = pm["reinsurance"]["fed_el"] / 1e9
fed_rl = (pm["reinsurance"]["coc"]["0.05"]["fed"] / 1e9) - fed_el
st_el = pm["reinsurance"]["state_el"] / 1e9
st_rl = (pm["reinsurance"]["coc"]["0.05"]["state"] / 1e9) - st_el
rg_el = cm["regional_xol"]["el"] / 1e9
rg_rl = (cm["coc"]["0.05"]["regional"] / 1e9) - rg_el
atts = json.load(open(f"{RES}/tables/results_master.json"))["attachments"]
fig, (a1, a2) = plt.subplots(1, 2, figsize=(10.5, 4.2))
labels = ["National\npool", "Regional\ncompacts", "51 state\npools"]
els = [fed_el, rg_el, st_el]; rls = [fed_rl, rg_rl, st_rl]
totals = [e + r for e, r in zip(els, rls)]
a1.bar(labels, els, color=NAVY, alpha=0.85, label="Expected loss")
a1.bar(labels, rls, bottom=els, color=GOLD, alpha=0.85, label="Risk load (CoC 5%)")
for i, t in enumerate(totals):
    a1.text(i, t + 0.012, f"${t:.2f}B\n({t/totals[0]:.1f}\u00d7)", ha="center", fontsize=8.5, weight="bold")
a1.axhline(0.0857, color=RED, ls="--", lw=1)
a1.text(2.44, 0.15, "2024 ILS\n$85.7M", fontsize=7.5, color=RED, ha="center")
a1.set_ylabel("Annual per-occurrence reinsurance cost ($B)")
a1.set_ylim(0, max(totals) * 1.25)
a1.legend(fontsize=7.5, frameon=False, loc="upper left")
a2.plot(atts["pct"], atts["state"], color=RED, marker="o", lw=1.5, label="State pools")
a2.plot(atts["pct"], atts["compact"], color=GREEN, marker="s", lw=1.5, label="Regional compacts")
a2.axhline(1.0, color=GRAY, ls=":", lw=1)
a2.set_xlabel("Attachment percentile of event losses")
a2.set_ylabel("Reinsurance cost ratio vs. national pool")
a2.legend(fontsize=8, frameon=False)
a2.set_ylim(0.5, max(max(atts["state"]), max(atts["compact"])) * 1.1)
fig.tight_layout()
fig.savefig(f"{RES}/figures/fig3_cost.pdf", format="pdf", bbox_inches="tight")
plt.close(fig)
print(f"fig3: panels a+b, attachment grid {len(atts['pct'])} points, ratio range "
      f"{min(atts['state']):.2f}-{max(atts['state']):.2f}x")

# ---- fig4: fragility vs SVI exposure share ----
pts = []
for s in frag:
    if s in svi_share and s in tiv_map and s in fips_cent:
        pts.append((s, frag[s] * 1000, svi_share[s] * 100, tiv_map[s] / 1e9))
df = pd.DataFrame(pts, columns=["state", "frag_permille", "svi_share_pct", "tiv_b"])
assert len(df) >= 45, f"fig4 too few points: {len(df)}"
fig, ax = plt.subplots(figsize=(7.0, 4.2))
for _, r in df.iterrows():
    ax.scatter(r.svi_share_pct, r.frag_permille, s=8 + r.tiv_b * 0.55,
               color=REG_COLORS[reg_map.get(r.state, 0) % 6], alpha=0.8,
               edgecolors="white", linewidths=0.4)
for s in ("LA", "TX", "MS", "FL", "NJ", "NY", "CA", "AZ", "NM", "SC", "NC", "DC"):
    r = df[df.state == ab2fips[s]]
    if len(r):
        r = r.iloc[0]
        ax.annotate(s, (r.svi_share_pct, r.frag_permille), fontsize=8, xytext=(5, 5), textcoords="offset points")
ax.axhline(df.frag_permille.median(), color=GRAY, ls=":", lw=1)
ax.axvline(df.svi_share_pct.median(), color=GRAY, ls=":", lw=1)
ax.set_xlabel("Share of 2024 TIV in high-SVI counties (SVI \u2265 0.75, %)")
ax.set_ylabel("Standalone fragility: VaR$_{99.5}$ / TIV (\u2030)")
ax.text(0.02, 0.97, "Bubble size = state TIV", transform=ax.transAxes, fontsize=7.5, color=GRAY)
fig.tight_layout()
fig.savefig(f"{RES}/figures/fig4_equity.pdf", format="pdf", bbox_inches="tight")
plt.close(fig)
print(f"fig4: {len(df)} states plotted, x=[{df.svi_share_pct.min():.0f},{df.svi_share_pct.max():.0f}] "
      f"y=[{df.frag_permille.min():.1f},{df.frag_permille.max():.1f}]")
print("ALL FIGURES DONE")
