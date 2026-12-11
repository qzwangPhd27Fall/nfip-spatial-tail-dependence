#!/usr/bin/env python3
"""9z: verify NFIP_tail.pdf pages + citation status + reference-list audit"""
import os, re, zlib

P = "/Volumes/UIBE-tran/NFIP_tail/paper"
pdf = os.path.join(P, "NFIP_tail.pdf")
st = os.stat(pdf)
print("pdf size:", st.st_size)
raw = open(pdf, "rb").read()
total = 0
for m in re.finditer(rb"stream\r?\n(.*?)endstream", raw, re.S):
    try:
        d = zlib.decompress(m.group(1))
        total += len(re.findall(rb"/Type\s*/Page[^s]", d))
    except Exception:
        pass
print("pages (in streams):", total)
for f in ("NFIP_tail.bbl", "NFIP_tail.aux", "NFIP_tail.log"):
    fp = os.path.join(P, f)
    print(f, "exists" if os.path.exists(fp) else "MISSING", os.path.getsize(fp) if os.path.exists(fp) else "")
# reference-list audit on the bbl if present
bbl = os.path.join(P, "NFIP_tail.bbl")
if os.path.exists(bbl):
    txt = open(bbl, encoding="utf-8", errors="ignore").read()
    items = re.findall(r"bibitem\[?[^\]]*\]?\{([^}]+)\}", txt)
    print(f"bibitems: {len(items)}")
    banned = ["castella", "porth", "crs", "wharton", "wojcik"]
    bad = [k for k in items if any(b in k.lower() for b in banned)]
    print("banned keys in reference list:", bad if bad else "NONE")
    for k in items:
        pass
    print("sample keys:", items[:8])
