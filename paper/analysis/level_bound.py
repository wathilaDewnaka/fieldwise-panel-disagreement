"""How far can a method get that knows only the rating level, and does the split carry over to AUC?

Scores recorded readings and stored predictions with field_disagreement.metrics.source_split.
Nothing is trained or fitted.

PROTOCOL, fixed before the first run and reported whatever it shows. Post hoc.
Bound   per field and fold, the largest Spearman rho that any function of the panel's level can
        reach (level_only_max), averaged as the primary metric is. Small strata inflate it, so
        a value corrected for the number of strata is printed as well:
        eta_c^2 = 1 - (1 - eta^2)(n - 1)/(n - number of strata).
AUC     the target is the paper's highly disputed pair (d in the top 10% of the field within
        the fold, ties included). AUC - 0.5 is split like rho. 95% intervals: fold-stratified,
        patient-clustered bootstrap, 1000 draws, ranks and strata held fixed.

    python level_bound.py LIDC | Chaksu | LNDb
"""
import sys, os
HERE = os.path.dirname(os.path.abspath(__file__)); coh = sys.argv[1]
src = open(os.path.join(HERE, "level_split.py"), encoding="utf8").read()
L = {"__file__": os.path.join(HERE, "level_split.py"), "__name__": "__main__"}
code = src.replace("PARTS = sys.argv[1:] or", "PARTS = [sys.argv[1]] or")
code = code.replace("def run(name, folds):", "def run(name, folds):\n    GOT.append((name, folds)); return\n\n\ndef _unused(name, folds):")
L["GOT"] = []
exec(compile(code, "ls", "exec"), L)
import numpy as np
from field_disagreement.metrics import source_split
crank, strat_mean, boots_for, ci = (L[k] for k in ("crank", "strat_mean", "boots_for", "ci"))
for name, folds in L["GOT"]:
    rng = np.random.default_rng(3); arms = [a for a in L["ARMS"] if all(a in f["preds"] for f in folds)]
    eta, etac, amax = [], [], []; pt = {a: np.zeros(3) for a in arms}; bt = {a: np.zeros((1000, 2)) for a in arms}
    for f in folds:
        D, st = f["D"], f["st"]; n, P = D.shape; HI = np.stack([(D[:, j] >= np.quantile(D[:, j], .9)).astype(float) for j in range(P)], 1)
        ok = [j for j in range(P) if 0 < HI[:, j].sum() < n]
        C = np.stack([np.bincount(b, minlength=n) for b in boots_for(f["cl"], rng, 1000)]).astype(float); N = C.sum(1, keepdims=True)
        for j in range(P):
            o = source_split(D[:, j], D[:, j], st[:, j]); e2 = o["level_only_max"] ** 2; k = len(np.unique(st[:, j]))
            eta.append(np.sqrt(e2)); etac.append(np.sqrt(max(0, 1 - (1 - e2) * (n - 1) / (n - k))))
        for j in ok:
            amax.append(source_split(D[:, j], HI[:, j], st[:, j], statistic="auc")["level_only_max"])
        Y = HI[:, ok] - HI[:, ok].mean(0); Yb = strat_mean(Y, st[:, ok])
        for a in arms:
            for p in f["preds"][a]:
                w = 1 / (len(folds) * len(f["preds"][a])); p = np.asarray(p, float)
                q = [source_split(p[:, j], HI[:, j], st[:, j], statistic="auc") for j in ok]
                g = [source_split(p[:, j], D[:, j], st[:, j])["total"] for j in range(P)]
                z = lambda v: 0.0 if np.isnan(v) else v
                pt[a] += np.array([np.mean([z(x["level"]) for x in q]), np.mean([z(x["within"]) for x in q]), np.nanmean(g) if not np.isnan(g).all() else 0]) * w
                s = crank(p[:, ok]); n1 = C @ HI[:, ok]; den = n1 * (N - n1)
                with np.errstate(all="ignore"):
                    v = [np.nanmean(np.where(den > 0, (C @ (s * M) - (C @ s) * (C @ M) / N) / den, np.nan), 1) for M in (Yb, Y - Yb)]
                bt[a] += np.stack(v, 1) * w
    print(f"\n=== {name}: best level-only rho {np.mean(eta):.3f} (corrected for the number of strata {np.mean(etac):.3f}); best level-only AUC {np.mean(amax) + .5:.3f}")
    for a in arms:
        l, w_, g = pt[a]; print(f"  {a:7s} rho {g:+.3f}   AUC {.5 + l + w_:.3f} = 0.5 {l:+.3f} {ci(bt[a][:, 0])} {w_:+.3f} {ci(bt[a][:, 1])}" +
              ("" if a == "H_fld" else f"   Field-disp minus it: level {pt['H_fld'][0] - l:+.3f} {ci(bt['H_fld'][:, 0] - bt[a][:, 0])}, within {pt['H_fld'][1] - w_:+.3f} {ci(bt['H_fld'][:, 1] - bt[a][:, 1])}"), flush=True)
