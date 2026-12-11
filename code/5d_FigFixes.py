#!/usr/bin/env python3
"""
5d_FigFixes.py — teacher-feedback figure fixes + new Figure 5

- fig1: regenerate with light-gray US state outline basemap
- fig2: x-axis from T=2, empirical points labeled "2005 (Katrina)" etc.
- fig3: ILS annotation moved to empty left area
- fig4: bubble-size legend added
- fig5: NEW (a) mispricing shading (A+/A-) vs event-engine benchmark;
       (b) per-state layer-price deviation profiles (strong vs weak dependence)
"""
import json
import duckdb
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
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

# ---- shared maps ----
km = con.execute(f"""
SELECT DISTINCT state, LEFT(county_fips,2) AS fips
FROM read_parquet('{INT}/claims_county_year.parquet')
""").fetchdf()
fips2ab = {r.fips: r.state for r in km.itertuples()}
ab2fips = {r.state: r.fips for r in km.itertuples()}
centroids = con.execute(f"""
SELECT state, AVG(latitude) AS lat, AVG(longitude) AS lon
FROM read_parquet('{RAW}/NfipClaimsV3.parquet')
WHERE state IS NOT NULL AND latitude BETWEEN 20 AND 52 AND longitude BETWEEN -125 AND -65
GROUP BY state
""").fetchdf()
cent_ab = {r.state: (r.lon, r.lat) for r in centroids.itertuples()}
fips_cent = {ab2fips[a]: v for a, v in cent_ab.items() if a in ab2fips}
loss_map = {ab2fips[r.state]: r.paid for r in con.execute(f"""
SELECT state, SUM(paid_real) AS paid FROM read_parquet('{INT}/event_state_paid.parquet') GROUP BY state
""").fetchdf().itertuples() if r.state in ab2fips}
regions = pd.read_parquet(f"{INT}/regions.parquet")
regions["state_fips"] = regions.state_fips.astype(str).str.zfill(2)
reg_map = dict(zip(regions.state_fips, regions.region))
REG_COLORS = [NAVY, ORANGE, GREEN, PURPLE, RED, GRAY]

# ---- basemap helper ----
states_geo = json.load(open(f"{RAW}/us_states.json"))

def draw_basemap(ax):
    for feat in states_geo["features"]:
        st_id = feat.get("id")
        if st_id in ("02", "15", "72", "78", "66", "60", "69"):  # AK/HI/territories
            continue
        g = feat["geometry"]
        polys = g["coordinates"] if g["type"] == "MultiPolygon" else [g["coordinates"]]
        for poly in polys:
            for ring in poly:
                xs = [p[0] for p in ring]
                ys = [p[1] for p in ring]
                ax.plot(xs, ys, color="#D5D8DC", lw=0.5, zorder=0.2)
    return ax

# ---- fig1: network with basemap ----
coo = pd.read_csv(f"{INT}/state_cooccurrence.csv")
coo["state_a"] = coo.state_a.astype(str).str.zfill(2)
coo["state_b"] = coo.state_b.astype(str).str.zfill(2)
thr = float(np.quantile(coo.share, 0.90))
edges = coo[coo.share >= thr]
tiv = con.execute(f"""
SELECT state_fips, tiv_bldg+tiv_cont AS tiv FROM read_parquet('{CLEAN}/master_state_year.parquet')
WHERE year = 2024
""").fetchdf()
tiv["state_fips"] = tiv.state_fips.astype(str).str.zfill(2)
tiv_map = dict(zip(tiv.state_fips, tiv.tiv))
nodes = [s for s in fips_cent if s in tiv_map]
fig, ax = plt.subplots(figsize=(10.5, 6.2))
draw_basemap(ax)
n_edges = 0
for _, e in edges.iterrows():
    if e.state_a in fips_cent and e.state_b in fips_cent:
        x1, y1 = fips_cent[e.state_a]; x2, y2 = fips_cent[e.state_b]
        ax.plot([x1, x2], [y1, y2], color=GRAY, lw=0.4 + 6 * (e.share - thr), alpha=0.4, zorder=1)
        n_edges += 1
for s in nodes:
    x, y = fips_cent[s]
    ax.scatter(x, y, s=np.sqrt(loss_map.get(s, 1) / 1e6) * 6, color=REG_COLORS[reg_map.get(s, 0) % 6],
               alpha=0.85, zorder=3, edgecolors="white", linewidths=0.4)
    ax.annotate(fips2ab[s], (x, y), fontsize=7.5, ha="center", va="center",
                color="white", weight="bold", zorder=4)
ax.set_xlim(-125, -66); ax.set_ylim(24, 50)
ax.set_xlabel("Longitude"); ax.set_ylabel("Latitude")
ax.set_axisbelow(True)
fig.tight_layout()
fig.savefig(f"{RES}/figures/fig1_network.pdf", format="pdf", bbox_inches="tight")
plt.close(fig)
print(f"fig1: nodes={len(nodes)} edges={n_edges} (basemap on)")

# ---- fig2: EP curves, T>=2, labeled empirical points ----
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
Lg = np.column_stack([marg[np.clip((Ug[:, j] * T).astype(int), 0, T - 1), j] for j in range(S)]).sum(axis=1)
ind = np.column_stack([rng.permutation(X[:, j]) for j in range(S)]).sum(axis=1)
event_nat = pd.read_parquet(f"{INT}/sim_annual.parquet").national.values
emp = X.sum(axis=1)
years = con.execute("SELECT DISTINCT year FROM master ORDER BY year").fetchdf().year.values

def ep_data(x):
    return np.quantile(x, [1 - 1 / rp for rp in (2, 5, 10, 25, 50, 100, 200, 500)])

fig, ax = plt.subplots(figsize=(7.0, 4.2))
rps = [2, 5, 10, 25, 50, 100, 200, 500]
ax.plot(rps, ep_data(event_nat) / 1e9, color=NAVY, lw=2, label="Event-based engine")
ax.plot(rps, ep_data(Lg) / 1e9, color=PURPLE, lw=1.5, ls="--", label="Annual Gaussian copula")
ax.plot(rps, ep_data(ind) / 1e9, color=GRAY, lw=1.5, ls=":", label="Independence")
# empirical points with Weibull plotting positions
order = np.argsort(emp)[::-1]
pos = 35.5 / (np.arange(1, len(emp) + 1))  # T+1 / rank
ax.scatter(pos, emp[order] / 1e9, s=14, color="black", zorder=5, label="Empirical 1990\u20132024")
# label big catastrophe years: "2005 (Katrina)" etc.
big = {2005: "2005 (Katrina)", 2012: "2012 (Sandy)", 2017: "2017 (Harvey)"}
for yr, lbl in big.items():
    if yr in years:
        idx = int(np.where(years == yr)[0][0])
        rk = int(np.where(order == idx)[0][0]) + 1
        xx = 35.5 / rk
        yy = emp[idx] / 1e9
        off = (6, 6)
        if yr == 2017:  # move Harvey label down-right to avoid Sandy collision
            off = (14, -12)
        ax.annotate(lbl, (xx, yy), fontsize=8, xytext=off, textcoords="offset points", color="black")
ax.axhspan(8, 11, color=GOLD, alpha=0.22, zorder=0)
ax.text(70, 9.5, "2024 NFIP\nreinsurance layer\n($8\u201311B)", fontsize=7.5, color="#7D6608", ha="center", va="center")
ax.set_xscale("log")
ax.set_xlim(2, 500)
ax.set_xticks(rps); ax.set_xticklabels([str(r) for r in rps])
ax.set_xlabel("Return period (years)")
ax.set_ylabel("National annual loss ($B, 2024)")
ax.legend(fontsize=8, loc="upper left", frameon=False)
fig.tight_layout()
fig.savefig(f"{RES}/figures/fig2_ep.pdf", format="pdf", bbox_inches="tight")
plt.close(fig)
print("fig2: EP curves regenerated, T from 2, catastrophe points labeled with year+name")

# ---- fig3: reinsurance cost, ILS annotation moved left ----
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
a1.text(-0.42, 0.13, "2024 ILS premium\n$85.7M", fontsize=7.5, color=RED, ha="left", va="bottom")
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
print("fig3: ILS annotation moved to left")

# ---- fig4: fragility vs SVI with bubble legend ----
simL = pd.read_parquet(f"{INT}/sim_state_annual.parquet")
simL.columns = [str(c) for c in simL.columns]
frag = {c: float(np.quantile(simL[c].values, 0.995)) / tiv_map[c] for c in simL.columns
        if c in tiv_map and tiv_map[c] > 0}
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
svi_share = ct.groupby("state_fips").apply(lambda g: g["hi"].sum() / g["tiv"].sum(), include_groups=False).astype(float).to_dict()
pts = []
for s in frag:
    if s in svi_share and s in tiv_map and s in fips_cent:
        pts.append((s, frag[s] * 1000, svi_share[s] * 100, tiv_map[s] / 1e9))
df = pd.DataFrame(pts, columns=["state", "frag_permille", "svi_share_pct", "tiv_b"])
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
# bubble-size legend
for tv in (50, 200, 600):
    ax.scatter([], [], s=8 + tv * 0.55, color=GRAY, alpha=0.6, label=f"${tv}B TIV")
ax.legend(title="State TIV (bubble size)", fontsize=7, frameon=False, loc="upper right",
          handletextpad=0.2, borderaxespad=0.4)
ax.set_xlabel("Share of 2024 TIV in high-SVI counties (SVI \u2265 0.75, %)")
ax.set_ylabel("Standalone fragility: VaR$_{99.5}$ / TIV (\u2030)")
fig.tight_layout()
fig.savefig(f"{RES}/figures/fig4_equity.pdf", format="pdf", bbox_inches="tight")
plt.close(fig)
print(f"fig4: {len(df)} states + bubble legend")

# ---- fig5: NEW mispricing shading + deviation profiles ----
pa = json.load(open(f"{RES}/tables/pricing_accuracy.json"))
qgrid = pa["meta"]["qgrid"]
MODELS = ["indep", "gauss_emp", "t5_emp", "exch_gauss", "exch_t"]
MLBL = {"indep": "Independence", "gauss_emp": "Gaussian (emp. \u03c1)", "t5_emp": "t5 (emp. \u03c1)",
        "exch_gauss": "Gaussian (exch.)", "exch_t": "t5 (exch.)"}
fig, (a1, a2) = plt.subplots(1, 2, figsize=(10.5, 4.2))
# panel (a): stacked A-/A+ bars, ylim fixed, in-bar share labels
mnames = MODELS
imas = [pa["ima"][m]["IMA"] / 1e6 for m in mnames]
ap = [pa["ima"][m]["Aplus"] / 1e6 for m in mnames]
am = [pa["ima"][m]["Aminus"] / 1e6 for m in mnames]
xa = np.arange(len(mnames))
width = 0.62
a1.bar(xa, am, width, color="#5DADE2", label="Underpricing $A^-$")
a1.bar(xa, ap, width, bottom=am, color="#E74C3C", label="Over-penalization $A^+$")
for i, m in enumerate(mnames):
    tot = imas[i]
    share_a = ap[i] / tot * 100
    a1.text(i, am[i] / 2, f"$A^-$ {100 - share_a:.0f}\u2009\\%", ha="center", va="center",
            fontsize=7, color="white", weight="bold")
    a1.text(i, am[i] + ap[i] / 2, f"$A^+$ {share_a:.0f}\u2009\\%", ha="center", va="center",
            fontsize=7, color="white", weight="bold")
    a1.text(i, tot + 10, f"{tot:.0f}", ha="center", fontsize=8.5, weight="bold")
a1.set_xticks(xa); a1.set_xticklabels([MLBL[m] for m in mnames], rotation=14, fontsize=7.5)
a1.set_ylabel("Integrated mispricing area (\$M/yr)")
a1.set_ylim(0, 440)
a1.set_title("(a) Pricing error vs. event engine (layers at q = 0.90, 0.95)")
a1.legend(fontsize=7.5, frameon=False, loc="upper left")
# panel (b): diverging horizontal bars at q=0.95
per = pa["per_state"]
states_sel = [("22", "LA"), ("28", "MS"), ("34", "NJ"), ("36", "NY"),
              ("12", "FL"), ("48", "TX"), ("19", "IA"), ("31", "NE")]
ypos = np.arange(len(states_sel))
for mi, m in enumerate(["indep", "gauss_emp", "exch_t"]):
    vals = [per[m][s] * 100 for s, _ in states_sel]
    a2.barh(ypos + (mi - 1) * 0.26, vals, height=0.24,
            color=[GRAY, PURPLE, RED][mi], alpha=0.9, label=MLBL[m])
a2.axvline(0, color="black", lw=0.8)
a2.set_yticks(ypos); a2.set_yticklabels([lbl for _, lbl in states_sel])
a2.set_xlabel("Layer-price deviation vs. engine at q = 0.95 (%)")
a2.set_title("(b) Spatial profile (negative = underpriced)")
a2.legend(fontsize=7, frameon=False, loc="lower right")
a2.set_xlim(-25, 400)
fig.tight_layout()
fig.savefig(f"{RES}/figures/fig5_mispricing.pdf", format="pdf", bbox_inches="tight")
plt.close(fig)
print("fig5: IMA bars (ylim 440, in-bar shares) + diverging spatial profiles")
print("ALL FIGURE FIXES DONE")
