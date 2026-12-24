#!/usr/bin/env python3
"""Clean the public AAVSO visual light curve of R Sct (1970-2024) into 3-day means."""
from pathlib import Path
import numpy as np, pandas as pd
R = Path(__file__).resolve().parents[1]; D = R / "data" / "raw" / "aavso_rsct"
rows = []
for f in sorted((D / "parts").glob("*.txt")):
    L = f.read_text(encoding="utf-8", errors="replace").splitlines(); h = L[0].split("@@@")
    a, b, c, g = h.index("JD"), h.index("mag"), h.index("band"), h.index("fainterThan"); w = h.index("by")
    for l in L[1:]:
        p = l.split("@@@")
        try:
            if p[c] == "Vis." and p[g] == "0": rows.append((float(p[a]), float(p[b]), p[w]))
        except (ValueError, IndexError): pass
d = pd.DataFrame(rows, columns=["jd", "mag", "obs"]); n0 = len(d)
d["r"] = d.jd.round(2); d = d.drop_duplicates(["r", "mag"]); d = d[d.mag.between(3.5, 9.5)]
med = d.groupby((d.jd // 15)).mag.transform("median"); d = d[(d.mag - med).abs() < 1.0]
g = d.groupby((d.jd // 3).astype(int)); o = pd.DataFrame(dict(jd=g.jd.mean(), mag=g.mag.median(), n=g.size(), sd=g.mag.std()))
o = o[o.n >= 2]; o["err"] = np.maximum(0.25 / np.sqrt(o.n), 0.03); o.to_csv(D / "rsct_visual_3day.csv", index=False, float_format="%.5f")
print(n0, "raw visual;", len(d), "kept;", len(o), "three-day means;", o.jd.min(), o.jd.max(), "sd", o.mag.std(), "median gap", o.jd.diff().median())
