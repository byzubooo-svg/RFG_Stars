"""Build lists/candidates.csv from the published tables (run once; inputs are public catalogs)."""
import re, sys
from pathlib import Path
import numpy as np, pandas as pd
src = Path(sys.argv[1]); cat = Path(sys.argv[2]); sys.path.insert(0, str(src))
from parse import blocks
hms = lambda n: (lambda g: (15 * (int(g[0]) + int(g[1]) / 60 + float(g[2]) / 3600), (-1 if g[3] == "-" else 1) * (int(g[4]) + int(g[5]) / 60 + float(g[6]) / 3600)))(re.match(r"J(\d\d)(\d\d)(\d\d\.\d+)([+-])(\d\d)(\d\d)(\d\d\.?\d*)", n).groups())
R = []; num = lambda x: pd.to_numeric(x, errors="coerce")
L = blocks(src / "J_MNRAS_454_1468.tsv"); S = blocks(src / "J_MNRAS_439_2211.tsv")["table45"]
for t, c in (("table4", "post-AGB"), ("table5", "post-RGB")):
    for _, r in L[t].iterrows(): a = hms(r.Name); R.append(dict(name=r.Name, sample="LMC", cls=c, ra=a[0], dec=a[1], teff=num(r.Teff), logg=num(r.logg), feh=num(r["[Fe/H]"]), lum=num(r.Lobs), lph=num(r.Lph), sed=str(r.SED).replace("Uncertain", "Uncer")))
for _, r in S.iterrows(): a = hms(r.Name); R.append(dict(name=r.Name, sample="SMC", cls={"p-AGB": "post-AGB", "p-RGB": "post-RGB"}[r.Type], ra=a[0], dec=a[1], teff=num(r.Teff), logg=num(r.logg), feh=num(r["[Fe/H]"]), lum=num(r.Lobs), lph=num(r.Lphot), sed=str(r.SED).replace("Uncertain", "Uncer")))
rx = re.compile(r"^(\S+)\s+(.*?)(\d\d):(\d\d):(\d\d\.\d+)\s+([+-])(\d\d):(\d\d):(\d\d\.?\d*)")
def ident(f):
    o = []
    for l in open(f, encoding="latin1"):
        m = rx.match(l)
        if m: g = m.groups(); o.append((g[0], g[1], 15 * (int(g[2]) + int(g[3]) / 60 + float(g[4]) / 3600), (-1 if g[5] == "-" else 1) * (int(g[6]) + int(g[7]) / 60 + float(g[8]) / 3600)))
    return pd.DataFrame(o, columns=["id", "typ", "ra", "dec"])
T = {r: ident(src / f"{r}_ident.dat") for r in ("lmc", "smc", "blg", "gd")}; P = {r: ident(src / f"lpv_{r}.dat") for r in ("lmc", "smc")}
for r, d in T.items():
    for _, x in d[d.typ.str.contains("RVTau")].iterrows(): R.append(dict(name=x.id, sample="RVTau-" + r.upper(), cls="RV Tau", ra=x.ra, dec=x.dec, ogle=f"ogle4/OCVS/{r}/t2cep|{x.id}"))
c = pd.read_csv(cat); done = set("AFGL2688 IRAS04296+3429 IRAS05113+1347 IRAS05341+0852 IRAS07134+1005 IRAS19500-1709 IRAS20000+3239 IRAS21289+5815 IRAS22223+4327 IRAS22272+5435 IRAS23304+6147 IRASZ02229+6208".split())
for _, x in c[c.ra.notna() & ~c.canon.isin(done)].iterrows(): R.append(dict(name=x.canon, sample="Galactic", cls="post-AGB candidate", ra=x.ra, dec=x.dec, teff=x.teff, lum=x.lum, sed=x.sed_class))
D = pd.DataFrame(R)
for i, x in D[D["sample"].isin(["LMC", "SMC"])].iterrows():     # OGLE photometry exists only for cataloged variables
    r = x["sample"].lower()
    for d, p in ((T[r], f"ogle4/OCVS/{r}/t2cep"), (P[r], f"ogle3/OIII-CVS/{r}/lpv")):
        s = np.hypot((d.ra - x.ra) * np.cos(np.radians(x.dec)), d.dec - x.dec) * 3600; k = s.idxmin()
        if s[k] < 1.0: D.loc[i, "ogle"] = f"{p}|{d.id[k]}"; break
D["teff_ok"] = D.teff.between(4000, 8500, inclusive="neither") | ((D.teff.isna()) & D["sample"].str.contains("RVTau|Galactic"))
D.to_csv(Path(__file__).parent / "lists/candidates.csv", index=False, float_format="%.6f")
print(D.groupby(["sample", "cls"]).agg(n=("name", "size"), teff_ok=("teff_ok", "sum"), ogle=("ogle", "count")))
print(D[D["sample"].isin(["LMC", "SMC"])].groupby("cls").sed.value_counts())
