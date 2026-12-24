"""Final pass: take OGLE photometry from the catalogs' own bulk archives (hundreds of single-file requests were refused with 403)
and retry the ZTF requests that timed out. Needs lc/ with log_all.csv from gaia_pass2.py --merge --no-retry."""
import argparse, io, sys, tarfile, tempfile, urllib.request
from concurrent.futures import ThreadPoolExecutor
import pandas as pd
from collect import H, OUT, ogle, ztf
from gaia_pass2 import clean, fn, show


def ogle_bulk(p, want):
    """{star: light curve} for the wanted IDs of one OGLE catalog"""
    P = {}
    with tempfile.TemporaryFile() as f:
        with urllib.request.urlopen(urllib.request.Request(f"https://www.astrouw.edu.pl/ogle/{p}/phot.tar.gz", headers={"User-Agent": "research-client"}), timeout=120) as r:
            while b := r.read(1 << 20): f.write(b)
        f.seek(0)
        with tarfile.open(fileobj=f, mode="r|gz") as z:
            for m in z:
                q = m.name.split("/"); i = q[-1].removesuffix(".dat")
                if m.isfile() and len(q) > 1 and q[-2] in ("I", "V") and i in want:
                    b = z.extractfile(m).read()
                    if b.strip(): d = pd.read_csv(io.BytesIO(b), sep=r"\s+", header=None, usecols=[0, 1, 2], names=["t", "mag", "err"]); d["survey"], d["band"] = "OGLE", q[-2]; P.setdefault(i, []).append(d)
    return {i: clean(pd.concat(v)) for i, v in P.items()}


if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("--test", nargs="*"); a = a.parse_args(); C = pd.read_csv(H / "lists/candidates.csv"); C = C[C.teff_ok].set_index("name", drop=False); K = C.ogle.dropna().str.split("|", expand=True); O = {}
    for p, g in K.groupby(0):
        if a.test and p not in a.test: continue
        d = ogle_bulk(p, set(g[1])); O |= {n: d[i] for n, i in g[1].items() if i in d}; print(p, "wanted", len(g), "found", len(d), flush=True)
    if a.test: print({n: d.groupby("band").size().to_dict() for n, d in list(O.items())[:4]}); sys.exit()
    L = pd.read_csv(OUT / "log_all.csv", dtype={"gaia_id": str}); assert L.name.is_unique and set(L.name) == set(C.name)

    def fix(r):
        f = OUT / fn(r["name"]); old = pd.read_parquet(f) if f.exists() else None; P = [] if old is None else [old[old.survey != "OGLE"]]
        if r["name"] in K.index:
            try: d = O[r["name"]] if r["name"] in O else ogle(C.loc[r["name"]]); r["OGLE"] = "ok" if d is not None and len(d) else "none"; P += [clean(d)] if r["OGLE"] == "ok" else []
            except Exception as e: r["OGLE"] = "ERROR " + repr(e)[:120]
        if str(r["ZTF"]).startswith("ERROR"):
            try: d = ztf(C.loc[r["name"]]); r["ZTF"] = "ok" if d is not None and len(d) else "none"; P += [clean(d)] if r["ZTF"] == "ok" else []
            except Exception as e: r["ZTF"] = "ERROR " + repr(e)[:120]
        P = [p for p in P if len(p)]
        if P: pd.concat(P).to_parquet(f, index=False)
        elif f.exists(): f.unlink()
        return r
    M = []
    with ThreadPoolExecutor(3) as ex:
        for k, r in enumerate(ex.map(fix, L.to_dict("records")), 1):
            M.append(r)
            if k % 50 == 0: print(k, "/", len(L), flush=True)
    M = pd.DataFrame(M)
    M.to_csv(OUT / "log_all.csv", index=False); show(M, ("Gaia", "OGLE", "ZTF"))
