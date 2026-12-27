#!/usr/bin/env python3
"""Population-model fits and nonlinearity tests of one star with the corrected errors (review/PLAN.md, I). Needs VUO_ERR.
  python scripts/r9_errors.py <star>"""
import json, os, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import r2_fits as F, r2_chaos as K, r5_review as X
from concurrent.futures import ProcessPoolExecutor
if __name__ == "__main__":
    assert os.environ.get("VUO_ERR"); s = sys.argv[1]; (F.OUT / "posteriors").mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(4) as ex:
        for r in ex.map(F.work, [("real", "real", s, m) for m in ("M2", "M4", "M52", "M2RN")]): print(r, flush=True)
    K.roessler(); K.run_star(s); d = json.loads((K.OUT / f"{s}.json").read_text())
    if d["testable"]:
        rng = np.random.default_rng(5); t, y, e, p = K.star_series(s); t, y, e = K.bin_series(t, y, e, p / 16); th, _ = K.fit_sho(t, y, e, p); T = K.statistic(t, y, e, th)[0]
        v = np.array([K.statistic(*a, K.fit_sho(*a, th[1])[0])[0] for a in (K.chaotic("rsct", t, e, th, rng) for _ in range(400))]); v = v[np.isfinite(v)]; d["tail_rsct"] = dict(n=len(v), frac_le=float((v <= T).mean())); (K.OUT / f"{s}.json").write_text(json.dumps(d, indent=1)); print(d["tail_rsct"])
    X.quad(s)
