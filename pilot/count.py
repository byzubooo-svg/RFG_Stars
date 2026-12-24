"""Apply the rules of CUTS.md and count the stars that pass."""
from pathlib import Path
import numpy as np, pandas as pd
H = Path(__file__).resolve().parent; D = pd.read_csv(H / "lists/candidates.csv"); L = pd.concat([pd.read_csv(f, dtype={"gaia_id": str}) for f in (H / "lc").glob("log_*.csv")]); D = D[D.teff_ok].merge(L, on="name", how="left"); R = []
for _, x in D.iterrows():
    f = H / "lc" / (x["name"].replace("/", "_") + ".parquet")
    if not f.exists(): R.append(dict(name=x["name"], survey="none", ok=False)); continue
    for s, g in pd.read_parquet(f).groupby("survey"):
        n = g.band.value_counts(); g = g[g.band.isin(n[n >= 25].index)]; r = dict(name=x["name"], survey=s, n=len(g), bands="/".join(sorted(g.band.unique())))
        if len(g):
            r["base"] = g.t.max() - g.t.min(); r["cad"] = np.unique(np.floor(g.t / 5)).size / max(r["base"], 1) * 80; b = g[g.band == g.band.value_counts().index[0]].sort_values("t"); t, y, e = b.t.values, b.mag.values, b.err.values
            for _ in range(3): c = np.polyfit(t - t.mean(), y, 1); d = y - np.polyval(c, t - t.mean()); k = np.abs(d - np.median(d)) < 5 * 1.4826 * np.median(np.abs(d - np.median(d))) + 1e-9; t, y, e = t[k], y[k], e[k]
            d = y - np.polyval(np.polyfit(t - t.mean(), y, 1), t - t.mean()); r["rms"] = d.std(); r["snr2"] = (d.var() - np.median(e ** 2)) / np.median(e ** 2)
            r["c1"], r["c2"], r["c3"], r["c4"] = r["n"] >= 80, r["base"] >= 1250, r["cad"] >= 2.5, r["snr2"] >= 4
        r["ok"] = bool(all(r.get(c, False) for c in ("c1", "c2", "c3", "c4"))); R.append(r)
R = pd.DataFrame(R); R.to_csv(H / "per_survey.csv", index=False); P = R[R.ok]; D["pass"] = D["name"].isin(P["name"]); D["surveys"] = D["name"].map(P.groupby("name").survey.agg("/".join)); D.to_csv(H / "result.csv", index=False)
print(D.groupby(["sample", "cls"])["pass"].agg(["size", "sum"])); print("\nwhy surveys fail (share passing each rule):"); print(R[R.survey != "none"].groupby("survey")[["c1", "c2", "c3", "c4", "ok"]].apply(lambda g: g.fillna(False).astype(bool).mean().round(2)))
print("\npassing by survey"); print(P.merge(D[["name", "sample"]], on="name").groupby(["sample", "survey"]).size()); q = D[D["pass"] & D["sample"].isin(["LMC", "SMC", "Galactic"])]; print("\nDECISION COUNT (LMC+SMC+Galactic):", len(q)); print(q.groupby(["sample", "cls", "sed"], dropna=False).size())
