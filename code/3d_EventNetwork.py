#!/usr/bin/env python3
"""
3d_EventNetwork.py

Event-level state co-occurrence structure (hypercluster evidence):
- state pair co-occurrence matrix: # events hitting both states / # events
- multi-state event size distribution
- top hub states (most co-occurrence)

Inputs:  data/intermediate/event_state_paid.parquet
Outputs:
- data/intermediate/state_cooccurrence.csv
- data/intermediate/hypercluster_stats.json
Date: 2026-12-11
"""
import csv
import json
import duckdb
import numpy as np

INT = "/Volumes/UIBE-tran/NFIP_tail/data/intermediate"
RES = "/Volumes/UIBE-tran/NFIP_tail/results/tables"
con = duckdb.connect()

# alpha->fips map
smap = con.execute(f"""
SELECT DISTINCT state, LEFT(county_fips,2) AS state_fips
FROM read_parquet('{INT}/claims_county_year.parquet')
""").fetchnumpy()
a2f = {str(smap["state"][i]): str(smap["state_fips"][i]) for i in range(len(smap["state"]))}

ev = con.execute(f"SELECT event, year, state, paid_real FROM read_parquet('{INT}/event_state_paid.parquet')").fetchdf()
ev["state"] = ev["state"].astype(str).map(a2f)
ev = ev.dropna(subset=["state"])
print(f"event-state rows: {len(ev)}")

# event list
events = sorted(ev.groupby(["event", "year"]).indices.keys())
n_events = len(events)
states = sorted(ev.state.unique())
S = len(states)
print(f"events: {n_events} | states: {S}")

# co-occurrence
rows = []
for i in range(S):
    for j in range(i + 1, S):
        a, b = states[i], states[j]
        ea = set(ev.loc[ev.state == a].set_index(["event", "year"]).index)
        eb = set(ev.loc[ev.state == b].set_index(["event", "year"]).index)
        co = len(ea & eb)
        rows.append(dict(state_a=a, state_b=b, n_co=co, share=co / n_events))

with open(f"{INT}/state_cooccurrence.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["state_a", "state_b", "n_co", "share"])
    w.writeheader(); w.writerows(rows)

shares = np.array([r["share"] for r in rows])
print(f"co-occurrence share: mean {shares.mean():.4f} | max {shares.max():.4f}")
order = np.argsort(-shares)
print("top 12 co-occurring state pairs:")
for k in order[:12]:
    print(f"  {rows[k]['state_a']}-{rows[k]['state_b']}: {rows[k]['n_co']} joint events ({rows[k]['share']*100:.1f}%)")

# event size distribution
sizes = ev.groupby(["event", "year"]).state.nunique().values
size_dist = {int(k): int(v) for k, v in zip(*np.unique(sizes, return_counts=True))}
print(f"\nevent size distribution (n states per event): {size_dist}")

stats = dict(
    n_events=n_events, n_states=S,
    size_distribution=size_dist,
    multi_state_share=float((sizes >= 3).mean()),
    top_pairs=[{**rows[k], "rank": i + 1} for i, k in enumerate(order[:20])],
)
with open(f"{RES}/hypercluster_stats.json", "w") as f:
    json.dump(stats, f, indent=2)
print(f"saved {RES}/hypercluster_stats.json")
print("\nDONE")
