"""Download light curves: python pilot/collect.py --shard i/n [--limit k]"""
import argparse, io, json, time, urllib.parse, urllib.request, zipfile, warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd
from astropy.io.votable import parse as votable
warnings.filterwarnings("ignore"); H = Path(__file__).resolve().parent; OUT = H / "lc"; OUT.mkdir(exist_ok=True)


def get(u, data=None, t=60, n=4):
    for k in range(n):
        try: return urllib.request.urlopen(urllib.request.Request(u, data=data, headers={"User-Agent": "research-client"}), timeout=t).read()
        except Exception as e:
            if getattr(e, "code", 0) == 404: return None
            err = e; time.sleep(4 * (k + 1))
    raise err


def tap(url, q): return pd.read_csv(io.BytesIO(get(url, urllib.parse.urlencode(dict(REQUEST="doQuery", LANG="ADQL", FORMAT="csv", QUERY=q)).encode())))


def gaia_lc(sid):
    b = get("https://gea.esac.esa.int/data-server/data?" + urllib.parse.urlencode(dict(RETRIEVAL_TYPE="EPOCH_PHOTOMETRY", ID=sid, RELEASE="Gaia DR4", FORMAT="votable")), t=90)
    if not b: return None
    if b[:2] == b"PK": z = zipfile.ZipFile(io.BytesIO(b)); b = z.read(z.namelist()[0])
    t = next(votable(io.BytesIO(b), verify="ignore").iter_tables()).to_table(); P = []
    for k in ("g", "bp", "rp"):
        f, e, tt, mg = (np.ma.filled(np.ma.asarray(t[f"{k}_{c}"], float), np.nan) for c in ("flux", "flux_error", "obs_time", "mag"))
        P.append(pd.DataFrame(dict(survey="Gaia", band={"g": "G", "bp": "BP", "rp": "RP"}[k], t=tt, mag=mg, err=1.0857 * e / f)))
    return pd.concat(P)


def gaia(x):
    q = tap("https://gea.esac.esa.int/tap-server/tap/sync", f"SELECT source_id,ra,dec,phot_g_mean_mag,ruwe FROM gaiadr4.gaia_source WHERE 1=CONTAINS(POINT('ICRS',ra,dec),CIRCLE('ICRS',{x.ra:.6f},{x.dec:.6f},{2.0/3600:.8f}))")
    if not len(q): return None, {}
    q["s"] = np.hypot((q.ra - x.ra) * np.cos(np.radians(x.dec)), q.dec - x.dec) * 3600; q = q.sort_values("s"); r = q.iloc[0]; sid = str(q.source_id.iloc[0])  # a mixed row is cast to float, which corrupts 19-digit IDs
    m = dict(gaia_id=sid, gaia_sep=round(float(r.s), 2), gaia_n2as=len(q), G=float(r.phot_g_mean_mag), ruwe=float(r.ruwe))
    return gaia_lc(sid), m


def ogle(x):
    if not isinstance(x.ogle, str): return None
    p, i = x.ogle.split("|"); P = []
    for b in "IV":
        r = get(f"https://www.astrouw.edu.pl/ogle/{p}/phot/{b}/{i}.dat")
        if r and r.strip(): d = pd.read_csv(io.BytesIO(r), sep=r"\s+", header=None, usecols=[0, 1, 2], names=["t", "mag", "err"]); d["survey"], d["band"] = "OGLE", b; P.append(d)
    return pd.concat(P) if P else None


def ztf(x):
    if x.dec < -28 or x["sample"] in ("LMC", "SMC"): return None
    q = tap("https://irsa.ipac.caltech.edu/TAP/sync", f"SELECT oid,filtercode,nobs FROM ztf.ztf_objects_dr24 WHERE CONTAINS(POINT('ICRS',ra,dec),CIRCLE('ICRS',{x.ra:.6f},{x.dec:.6f},{3/3600:.6f}))=1 AND nobs>=25"); P = []
    for f, g in q.groupby("filtercode"):
        o = int(g.sort_values("nobs").oid.iloc[-1]); r = get(f"https://irsa.ipac.caltech.edu/cgi-bin/ZTF/nph_light_curves?ID={o}&BAD_CATFLAGS_MASK=32768&FORMAT=CSV", t=90)
        d = pd.read_csv(io.BytesIO(r))
        if len(d): d = d[d.catflags == 0]; P.append(pd.DataFrame(dict(survey="ZTF", band=f, t=d.hjd, mag=d.mag, err=d.magerr)))
    return pd.concat(P) if P else None


def one(x):
    m = dict(name=x["name"]); P = []
    for n, f in (("Gaia", gaia), ("OGLE", ogle), ("ZTF", ztf)):
        try:
            r = f(x)
            if n == "Gaia": r, a = r; m |= a
            if r is not None and len(r): P.append(r)
            m[n] = "ok" if r is not None and len(r) else "none"
        except Exception as e: m[n] = "ERROR " + repr(e)[:120]
    if P: d = pd.concat(P); d = d[np.isfinite(d.t) & np.isfinite(d.mag) & (d.err > 0) & (d.err < 1)]; d.to_parquet(OUT / (x["name"].replace("/", "_") + ".parquet"), index=False)
    return m


if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("--shard", default="0/1"); a.add_argument("--limit", type=int, default=0); a = a.parse_args(); i, n = map(int, a.shard.split("/"))
    D = pd.read_csv(H / "lists/candidates.csv"); D = D[D.teff_ok].iloc[i::n]; D = D.iloc[:a.limit] if a.limit else D; t = time.time()
    with ThreadPoolExecutor(3) as ex: M = list(ex.map(one, [r for _, r in D.iterrows()]))
    M = pd.DataFrame(M); M.to_csv(OUT / f"log_{i}.csv", index=False); print(len(M), "stars", round(time.time() - t), "s"); print({k: M[k].astype(str).str[:5].value_counts().to_dict() for k in ("Gaia", "OGLE", "ZTF")}); print(M[M.apply(lambda r: any(str(v).startswith("ERROR") for v in r), axis=1)].head(5).to_string())
