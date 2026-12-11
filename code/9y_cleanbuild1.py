#!/usr/bin/env python3
"""9y: clean rebuild of NFIP_tail PDF (remove stale intermediates via Python)"""
import os

P = "/Volumes/UIBE-tran/NFIP_tail/paper"
for f in ("NFIP_tail.aux", "NFIP_tail.bbl", "NFIP_tail.blg",
          "NFIP_tail.log", "NFIP_tail.pdf"):
    fp = os.path.join(P, f)
    if os.path.exists(fp):
        os.remove(fp)
        print("removed", f)
print("cleanup done")
