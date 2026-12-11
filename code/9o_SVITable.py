#!/usr/bin/env python3
"""
9o_SVITable.py (v2) — finalize Table 4: per-state XoL surcharge + annualized LR
"""
import json
import duckdb
import pandas as pd

CLEAN = "/Volumes/UIBE-tran/NFIP_tail/data/clean"
RAW = "/Volumes/UIBE-tran/NFIP_tail/data/raw"
RES = "/Volumes/UIBE-tran/NFIP_tail/results/tables"
con = duckdb.connect()

M = json.load(open(f"{RES}/results_master.json"))
N_YEARS = 16

svi = pd.read_csv(f"{RAW}/svi2020_us_county.csv")
svi["FIPS"] = svi.FIPS.astype(str).str.zfill(5)
svi = svi[["FIPS", "RPL_THEMES"]].dropna()
svi.columns = ["county_fips", "svi"]

county_tiv = con.execute(f"SELECT * FROM read_parquet('{CLEAN}/master_county_year.parquet')").fetchdf()
county_tiv["county_fips"] = county_tiv.county_fips.astype(str).str.zfill(5)
ct = county_tiv.merge(svi, on="county_fips", how="left").dropna(subset=["svi"])
ct["q"] = pd.qcut(ct["svi"], 4, labels=["Q1", "Q2", "Q3", "Q4"])
ct24 = ct[ct.year == 2024].copy()
ct_all = ct[(ct.year >= 2009) & (ct.year <= 2024)]

prem_map = {s: v for s, v in M["pools"]["state_xol"]["premiums_by_state"].items()}
prem_base = con.execute(f"""
SELECT state_fips, SUM(premium) AS prem FROM read_parquet('{CLEAN}/master_state_year.parquet')
WHERE year = 2024 GROUP BY 1
""").fetchdf()
prem_base["state_fips"] = prem_base.state_fips.astype(str).str.zfill(2)
prem_base["rate_add"] = prem_base.state_fips.map(prem_map).fillna(0.0) / prem_base.prem
rate_add_map = dict(zip(prem_base.state_fips, prem_base.rate_add))
ct24["rate_add"] = ct24.state_fips.map(rate_add_map).fillna(0.0)

rows = []
tot_tiv = float(ct24.tiv_bldg.sum() + ct24.tiv_cont.sum())
for q in ["Q1", "Q2", "Q3", "Q4"]:
    g = ct24[ct24.q == q]
    cq = ct_all[ct_all.q == q]
    tiv_q = float(g.tiv_bldg.sum() + g.tiv_cont.sum())
    prem_q = float(g.premium.sum())
    loss_q = float(cq.paid_total.sum())
    rows.append(dict(quartile=q, n_counties=int(len(g)),
                     tiv=tiv_q, premium=prem_q,
                     n_policies=float(g.n_policies.sum()),
                     claims_2009_24=loss_q,
                     loss_ratio=loss_q / max(tiv_q, 1e-9) / N_YEARS,
                     eff_rate=prem_q / max(tiv_q, 1e-9),
                     mean_rate_add=float(g.rate_add.mean()),
                     tiv_share=float(tiv_q / tot_tiv)))
print("Table 4 final (annualized):")
for r in rows:
    print(f"  {r['quartile']}: TIV ${r['tiv']/1e9:.0f}B ({r['tiv_share']*100:.1f}%) | "
          f"annLR {r['loss_ratio']*1000:.2f}\u2030 | rate {r['eff_rate']*1000:.2f}\u2030 | "
          f"add {r['mean_rate_add']*1000:.2f}\u2030 | pol {r['n_policies']/1e6:.2f}M")

ct24["hi_tiv"] = ct24.apply(lambda r: (r.tiv_bldg + r.tiv_cont) if r.svi >= 0.75 else 0.0, axis=1)
ct24["all_tiv"] = ct24.tiv_bldg + ct24.tiv_cont
share = ct24.groupby("state_fips").apply(lambda g: g["hi_tiv"].sum() / g["all_tiv"].sum(), include_groups=False)
share_sorted = share.sort_values(ascending=False)
print("\nstate high-SVI share (>=0.75) top 10 + CA/AZ/MS/LA:")
for s in list(share_sorted.head(10).index) + ["06", "04", "28", "22"]:
    if s in share:
        print(f"  {s}: {share[s]*100:.1f}%")

M["svi_table4"] = rows
M["svi_state_share"] = {s: float(v) for s, v in share.items()}
M["svi_tiv_total"] = tot_tiv
with open(f"{RES}/results_master.json", "w") as f:
    json.dump(M, f, indent=2)
print("\nresults_master.json finalized")
print("DONE")
