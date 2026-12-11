#!/usr/bin/env python3
"""
8d_UnnamedReclass.py — sensitivity: do unnamed (background) claims belong to
named events?

Test: background claims (floodEvent missing/generic) whose dateOfLoss falls
within +-7 days of a named event's anchor date, in a state that the event hit,
are reclassified as event claims. Report how the 75% multi-state loss share
and total catalogued loss change.

Outputs: results/tables/unnamed_reclass.json
"""
import json
import duckdb
import numpy as np
import pandas as pd

INT = "/Volumes/UIBE-tran/NFIP_tail/data/intermediate"
RAW = "/Volumes/UIBE-tran/NFIP_tail/data/raw"
RES = "/Volumes/UIBE-tran/NFIP_tail/results/tables"
con = duckdb.connect()

# named events: anchor dates per state (from event_state_paid) - use event master dates
ev = con.execute(f"SELECT event, year, state, paid_real FROM read_parquet('{INT}/event_state_paid.parquet')").fetchdf()
# anchor date per event: min dateOfLoss among claims with that floodEvent
anchors = con.execute(f"""
SELECT floodEvent AS event, MIN(dateOfLoss) AS t0
FROM read_parquet('{RAW}/NfipClaimsV3.parquet')
WHERE floodEvent IS NOT NULL AND yearOfLoss BETWEEN 1990 AND 2024
GROUP BY floodEvent
""").fetchdf()
anchors["t0"] = pd.to_datetime(anchors.t0)
ev = ev.merge(anchors, on="event", how="left")
ev = ev.dropna(subset=["t0"])
# event state set: states hit by each event
ev_states = ev.groupby("event")["state"].agg(set).to_dict()

bg = con.execute(f"""
SELECT state, dateOfLoss, amountPaidOnBuildingClaim+amountPaidOnContentsClaim AS paid
FROM read_parquet('{RAW}/NfipClaimsV3.parquet')
WHERE (floodEvent IS NULL OR floodEvent = '') AND yearOfLoss BETWEEN 1990 AND 2024
""").fetchdf()
bg["dateOfLoss"] = pd.to_datetime(bg.dateOfLoss)
bg["paid"] = bg.paid.fillna(0.0)
total_bg = float(bg.paid.sum())
print(f"background claims: {len(bg):,} | paid ${total_bg/1e9:.1f}B")

# reclassify if date within 7 days of an event anchor AND state in event footprint
reclassified = 0.0
for _, r in ev.drop_duplicates("event").iterrows():
    m = (bg.dateOfLoss >= r.t0) & (bg.dateOfLoss <= r.t0 + pd.Timedelta(days=7))
    if m.any():
        sub = bg.loc[m]
        sub = sub[sub.state.isin(ev_states.get(r.event, set()))]
        reclassified += float(sub.paid.sum())

ev_total = float(ev.paid_real.sum())
out = dict(
    total_background=total_bg,
    background_share_unnamed=total_bg / (total_bg + ev_total),
    reclassified_share_of_background=reclassified / max(total_bg, 1e-9),
    catalog_share_multi_state_before=0.75,  # from 3b (78 events / $57.0B of $76.4B)
    catalog_total_after=ev_total + reclassified,
    catalog_total_before=ev_total,
    reclass_growth=reclassified / max(ev_total, 1e-9),
)
print(f"reclassified within event windows: ${reclassified/1e9:.2f}B "
      f"({out['reclassified_share_of_background']*100:.1f}% of background)")
print(f"catalog growth if reclassified: +{out['reclass_growth']*100:.1f}%")
with open(f"{RES}/unnamed_reclass.json", "w") as f:
    json.dump(out, f, indent=2)
print("DONE")
