"""Second Gaia pass. The first pass rounded the 19-digit source IDs, so most Gaia requests named stars that do not exist.
collect: python pilot/gaia_pass2.py --shard i/n [--limit k]     merge: python pilot/gaia_pass2.py --merge"""
import argparse, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd
from collect import H, OUT, get, tap, gaia_lc, ogle, ztf
G2 = H / "gaia2"; G2.mkdir(exist_ok=True); fn = lambda n: n.replace("/", "_") + ".parquet"
clean = lambda d: d[np.isfinite(d.t) & np.isfinite(d.mag) & (d.err > 0) & (d.err < 1)]


def ids(D):
    w = " OR ".join(f"1=CONTAINS(POINT('ICRS',ra,dec),CIRCLE('ICRS',{x.ra:.6f},{x.dec:.6f},{2/3600:.8f}))" for x in D.itertuples())
    q = tap("https://gea.esac.esa.int/tap-server/tap/sync", f"SELECT source_id,ra,dec,phot_g_mean_mag,ruwe FROM gaiadr4.gaia_source WHERE {w}"); R = []
    for x in D.itertuples():
        s = np.hypot((q.ra - x.ra) * np.cos(np.radians(x.dec)), q.dec - x.dec) * 3600; k = s[s <= 2.0]
        if len(k): j = k.idxmin(); R.append(dict(name=x.name, gaia_id=str(q.source_id[j]), gaia_sep=round(k[j], 2), gaia_n2as=len(k), G=q.phot_g_mean_mag[j], ruwe=q.ruwe[j]))
        else: R.append(dict(name=x.name))
    return R


def one(m):
    if "gaia_id" not in m: return m | dict(Gaia="none")
    try:
        d = gaia_lc(m["gaia_id"])
        if d is None or not len(d): return m | dict(Gaia="none")
        clean(d).to_parquet(G2 / fn(m["name"]), index=False); return m | dict(Gaia="ok")
    except Exception as e: return m | dict(Gaia="ERROR " + repr(e)[:120])


def merge(retry=True):
    C = pd.read_csv(H / "lists/candidates.csv").set_index("name", drop=False); N = pd.concat([pd.read_csv(f, dtype={"gaia_id": str}) for f in G2.glob("log_*.csv")]); fs = sorted(OUT.glob("log_*.csv"))
    L = pd.concat([pd.read_csv(f, dtype={"gaia_id": str}) for f in fs])[["name", "OGLE", "ZTF"]].merge(N, on="name", how="outer"); assert L.name.is_unique and len(L) == C.teff_ok.sum(), (len(L), C.teff_ok.sum())

    def fix(i):
        r = L.loc[i].to_dict(); f = OUT / fn(r["name"]); P = []
        if f.exists(): d = pd.read_parquet(f); P.append(d[d.survey != "Gaia"])
        for s, g in (("OGLE", ogle), ("ZTF", ztf)):
            if retry and str(r[s]).startswith("ERROR"):
                try: d = g(C.loc[r["name"]]); r[s] = "ok" if d is not None and len(d) else "none"; P += [clean(d)] if r[s] == "ok" else []
                except Exception as e: r[s] = "ERROR " + repr(e)[:120]
        if (G2 / fn(r["name"])).exists(): P.append(pd.read_parquet(G2 / fn(r["name"])))
        P = [p for p in P if len(p)]
        if P: pd.concat(P).to_parquet(f, index=False)
        elif f.exists(): f.unlink()
        return r
    with ThreadPoolExecutor(4) as ex: M = pd.DataFrame(ex.map(fix, L.index))
    for f in fs: f.unlink()
    M.to_csv(OUT / "log_all.csv", index=False); show(M, ("Gaia", "OGLE", "ZTF"))


def show(M, K):
    print({k: M[k].astype(str).str[:5].value_counts().to_dict() for k in K}); print(M[M.apply(lambda r: any(str(r[k]).startswith("ERROR") for k in K), axis=1)].to_string())


if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("--shard", default="0/1"); a.add_argument("--limit", type=int, default=0); a.add_argument("--merge", action="store_true"); a.add_argument("--no-retry", action="store_true"); a = a.parse_args()
    if a.merge: merge(not a.no_retry)
    else:
        i, n = map(int, a.shard.split("/")); D = pd.read_csv(H / "lists/candidates.csv"); D = D[D.teff_ok].iloc[i::n]; D = D.iloc[:a.limit] if a.limit else D; t = time.time()
        M = [m for k in range(0, len(D), 20) for m in ids(D.iloc[k:k + 20])]; print("matched", sum("gaia_id" in m for m in M), "of", len(M), round(time.time() - t), "s"); R = []
        with ThreadPoolExecutor(3) as ex:
            for m in ex.map(one, M):
                R.append(m)
                if len(R) % 10 == 0: print(len(R), "/", len(M), round(time.time() - t), "s", flush=True)
        M = pd.DataFrame(R); M.to_csv(G2 / f"log_{i}.csv", index=False); show(M, ("Gaia",))
