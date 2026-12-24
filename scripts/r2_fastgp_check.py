"""Compare the compiled likelihood with the original celerite2 likelihood on real cadences."""
import sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, r2_fits as F, r2_fastgp as G
rng = np.random.default_rng(0); worst = 0
for c in F.STARS:
    lc = F.real_lc(c); nb = lc["n_bands"]; f = G.make_ll(lc); A = B = 0
    for m in F.NCORE:
        for i in range(12):
            x = [rng.uniform(.005, .5), np.exp(rng.uniform(np.log(15), np.log(250))), rng.uniform(.03, 1.99), rng.uniform(.002, .2), rng.uniform(2, 2000)]; j = rng.uniform(.001, .2, nb); s = np.r_[1, rng.uniform(.4, 1.3, nb - 1)]
            t = time.time(); a = F.R.gp_linear_loglike(F.kernel(m, x), lc["t"], lc["y"], lc["err"], lc["b_idx"], nb, j, s); A += time.time() - t
            b = f(m, x, j, s) if i == 0 else None; t = time.time(); b = f(m, x, j, s); B += time.time() - t
            if abs(a - b) > worst: worst = abs(a - b); wh = (c, m, a, b)
    print(f"{c:16s} original {A/48*1e3:.2f} ms  compiled {B/48*1e3:.3f} ms", flush=True)
print("largest difference (nats):", worst, wh)
