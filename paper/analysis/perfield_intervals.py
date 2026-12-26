"""Per-field rho of an arm with its own 95% interval (Fig. 2). Scoring of stored predictions
only: fold-stratified, patient-clustered bootstrap, 1000 draws, ranks held fixed.

    python perfield_intervals.py LIDC | Chaksu
"""
import sys, os
HERE = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(HERE, "level_bound.py"), encoding="utf8").read()
B = {"__file__": os.path.join(HERE, "level_bound.py"), "__name__": "lb"}
exec(compile(src[:src.index("\nfor name, folds in L[\"GOT\"]:")], "lb", "exec"), B)
import numpy as np
name, folds = B["L"]["GOT"][0]; crank, boots_for = B["crank"], B["boots_for"]; rng = np.random.default_rng(5)
P = folds[0]["D"].shape[1]; pt = {a: np.zeros(P) for a in ("H_fld", "P_emd", "D_reg")}; bt = {a: np.zeros((1000, P)) for a in pt}
for f in folds:
    r = crank(f["D"]); C = np.stack([np.bincount(b, minlength=len(r)) for b in boots_for(f["cl"], rng, 1000)]).astype(float); N = C.sum(1, keepdims=True)
    cov = lambda u, v: C @ (u * v) - (C @ u) * (C @ v) / N
    for a in pt:
        for p in f["preds"][a]:
            s = crank(p); w = 1 / (len(folds) * len(f["preds"][a]))
            pt[a] += (s * r).sum(0) / np.sqrt((s ** 2).sum(0) * (r ** 2).sum(0)) * w; bt[a] += cov(s, r) / np.sqrt(cov(s, s) * cov(r, r)) * w
for a in pt:
    lo, hi = np.percentile(bt[a], [2.5, 97.5], axis=0); print(name, a, [round(float(x), 3) for x in pt[a]], [round(float(x), 3) for x in lo], [round(float(x), 3) for x in hi])
