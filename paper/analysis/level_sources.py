"""Exact split of a disagreement score by source, and a test of the split on planted truth.

Scores recorded readings and stored predictions. No network or image model is trained; the
only fits are linear regressions of the experts' recorded readings on each other. Post hoc.

Split    rho = level + habit + remainder, exact for every method, field and fold.
         r is the centred rank of the recorded disagreement, r_bar its stratum mean
         (level_split.py). Habits (Chaksu, where experts are identified): each expert's
         deviation from the mean of the other four is regressed on the camera and the ten
         levels of the other four, on the other four folds. Four fifths of the fitted value (the
         deviation from the five-expert mean) is subtracted from the expert's reading. a is the
         centred rank of the disagreement of the adjusted readings, a_bar its stratum mean.
             remainder = a - a_bar,  habit = (r - r_bar) - (a - a_bar).
         The three sum to r, so the three parts sum to rho. A negative habit part means that
         the habits hide something the method ranks.
Ceiling  the parts scored by a perfect ranking (s = r).
Truth    Chaksu readings are simulated from the recorded panel means, with noise that differs
         between experts as recorded and otherwise depends on the level only, with or without
         the fitted habits, and with or without planted disputes (each image and field
         multiplies its noise SD by exp(tau z - tau^2); SD ratio 1.3 between z = +1 and -1).
         Three signals that each know one source (the level with noise, the habit-implied SD,
         the planted z) are scored; the split is recomputed from the simulated readings alone.
         On LIDC-IDRI (no reader identities) the two-part split is tested the same way, with
         disputes planted in the partial credit model of level_robust.py. This also gives the
         within-level score of a method that knew planted disputes of a given size.
History  The protocol required each signal's within-level score to fall in its own part. Two
         earlier habit terms failed and were dropped: one linear slope on the rank of the
         habit-implied SD (a habit signal scored 0.045 habit, 0.074 remainder; Field-disp 0.180 +
         0.023 + 0.125), and the mean rank over simulated habit-only panels (0.050 and 0.068; not
         scored on the arms). level_robust.py fits the habits on the panel mean, which contains
         the expert's own reading, so an odd reading can pass as a habit; the other-four version
         here is the one reported. The other fits are printed for comparison.
Draws    100 per setting on LIDC-IDRI, 40 on Chaksu. Intervals for the arms: fold-stratified,
         patient-clustered bootstrap, 1000 draws, strata and habits held fixed.

    python level_sources.py Chaksu ; python level_sources.py truth ; python level_sources.py LIDC
"""
import sys, os
HERE = os.path.dirname(os.path.abspath(__file__)); part = sys.argv[1]
src = open(os.path.join(HERE, "level_robust.py"), encoding="utf8").read()
N = {"__file__": os.path.join(HERE, "level_robust.py"), "__name__": "lr"}
if part == "LIDC":
    sys.argv = [sys.argv[0], "LIDC", "labelled", "0"]
    exec(compile(src[:src.index("    which, tau = sys.argv")], "lr", "exec"), N)
else:
    sys.argv = [sys.argv[0], "Chaksu"]
    exec(compile(src[:src.index('    for nm, a in (("as recorded"')], "lr", "exec"), N)
import numpy as np
L, crank, strat_mean, parts, parts_boot, ci = (N[k] for k in ("L", "crank", "strat_mean", "parts", "parts_boot", "ci"))
rng = np.random.default_rng(0); ND = 100
show = lambda v: f"{v.mean():+.3f} [{np.percentile(v, 2.5):+.3f}, {np.percentile(v, 97.5):+.3f}]"

if part != "LIDC":
    Y0, fold, cam, dc, std, C, F = (N[k] for k in ("Y", "fold", "cam", "dc", "std", "C", "F"))
    scale = lambda M: np.where(np.arange(10) < 3, 1.0, M)          # ratios: absolute; sizes: relative

    def level(M):
        V = M.copy()
        for c in np.unique(cam):
            V[cam == c, 3:] /= np.median(M[cam == c], 0)[3:]
        return V

    def habits(Y, fit="others"):
        """(N, 5, 10) cross-fitted systematic deviation of each expert from the panel mean."""
        f = np.zeros_like(Y)
        for e in range(5):
            O = Y.mean(1) if fit == "panel" else np.delete(Y, e, 1).mean(1)
            t, V = (Y[:, e] - O) / scale(O), std(level(O))
            for k in range(5):
                tr, te = fold != k, fold == k
                for j in (range(10) if fit == "own field" else [slice(None)]):
                    X = dc if fit == "offset" else np.c_[dc, V[:, j]]
                    f[te, e, j] = X[te] @ np.linalg.lstsq(X[tr], t[tr, j], rcond=None)[0]
        f = f if fit == "panel" else .8 * f
        return f - f.mean(1, keepdims=True)

    def deviations(Y):
        M = Y.mean(1); return (Y - M[:, None]) / scale(M)[:, None], level(M)

    def split(Y, fit="others"):
        E, LV = deviations(Y); d, a = E.std(1), (E - habits(Y, fit)).std(1); q = []
        for k in range(5):
            m = fold == k; r, A = crank(d[m]), crank(a[m]); st = L["strata_binned"](LV[m], cam[m])
            q.append((r, strat_mean(r, st), A - strat_mean(A, st)))
        return q

    def three(s, r, rb, a):
        lv, wi = parts(s, r, rb); rem = parts(s, r, a)[0]
        return np.array([lv, wi - rem, rem])

    if part == "Chaksu":
        E, _ = deviations(Y0); f = habits(Y0)
        print("share of the experts' deviation variance explained, per field:", np.round(1 - ((E - f) ** 2).sum((0, 1)) / (E ** 2).sum((0, 1)), 2))
        for fit in ("others", "own field", "offset", "panel"):
            q = split(Y0, fit); cl = np.mean([three(r, r, rb, a) for r, rb, a in q], 0)
            print(f"\nhabits fitted on: {fit}. level + habit + remainder. Perfect ranking: {cl[0]:.3f} + {cl[1]:.3f} + {cl[2]:.3f}"); P = {}
            for arm in ("H_fld", "P_emd", "D_reg", "B_kl", "C_emd", "A_cls", "R_rr", "U_edl", "H_fldp", "H_disp") if fit == "others" else ("H_fld", "P_emd", "B_kl"):
                t, bt = np.zeros(3), np.zeros((1000, 3))
                for k, (r, rb, a) in enumerate(q):
                    for s in F[k]["pr"][arm]:
                        w = 1 / (5 * len(F[k]["pr"][arm])); t += three(s, r, rb, a) * w
                        u, v = parts_boot(s, r, rb, C[k]), parts_boot(s, r, a, C[k])[:, 0]
                        bt += np.c_[u[:, 0], u[:, 1] - v, v] * w
                P[arm] = (t, bt); T, B = P["H_fld"]
                print(f"  {arm:7s} {t.sum():+.3f} = {t[0]:+.3f} {ci(bt[:, 0])} + {t[1]:+.3f} {ci(bt[:, 1])} + {t[2]:+.3f} {ci(bt[:, 2])}" +
                      ("" if arm == "H_fld" else f"   Field-disp minus it: habit {T[1] - t[1]:+.3f} {ci(B[:, 1] - bt[:, 1])}, remainder {T[2] - t[2]:+.3f} {ci(B[:, 2] - bt[:, 2])}"), flush=True)
        X2 = N["X2"]
        for nm, a in (("as recorded", (E, None)), ("habits removed", (E - f, None)), ("+ all ten levels, squares, camera", (E - f, X2))):
            t, bt = N["pairrho"](*a); print(f"  pair-to-pair rho at equal level, {nm:36s} {t[1]:+.3f} {ci(bt)}", flush=True)
        d = N["res"](crank((E - f).std(1)), X2); P = {}
        for arm in ("H_fld", "P_emd", "D_reg", "B_kl", "H_disp", "H_fldp"):
            t, bt = 0, np.zeros(1000)
            for k in range(5):
                r = crank(d[fold == k]); rb = strat_mean(r, N["st"][fold == k])
                for s in F[k]["pr"][arm]:
                    w = 1 / (5 * len(F[k]["pr"][arm])); t += parts(s, r, rb)[1] * w; bt += parts_boot(s, r, rb, C[k])[:, 1] * w
            P[arm] = (t, bt)
            print(f"  habits and all ten levels removed, within level: {arm:7s} {t:+.3f} {ci(bt)}   Field-disp minus it {P['H_fld'][0] - t:+.3f} {ci(P['H_fld'][1] - bt)}", flush=True)
    else:
        E, LV = deviations(Y0); M = Y0.mean(1); SC = scale(M); lin = habits(Y0)
        X = np.c_[dc, std(LV), std(LV) ** 2]
        sq = np.stack([X @ np.linalg.lstsq(X, E[:, e], rcond=None)[0] for e in range(5)], 1)
        v = (E - lin) ** 2; ue = np.sqrt(v.mean(0) / v.mean((0, 1))); sg = np.sqrt(strat_mean(v.sum(1) / 4, N["st"]))
        for name, hab, ratio in (("level only", 0 * lin, 1), ("habits", lin, 1), ("nonlinear habits", sq, 1), ("disputes 1.3", 0 * lin, 1.3), ("habits and disputes 1.3", lin, 1.3)):
            tau = np.log(ratio) / 2; R = {"level": [], "habit": [], "dispute": []}; hs = (hab if hab.any() else lin).std(1)
            for _ in range(40):
                z = rng.normal(size=M.shape); sig = sg * np.exp(tau * z - tau ** 2)
                q = split(M[:, None] + SC[:, None] * (hab + sig[:, None] * ue[None] * rng.normal(size=Y0.shape)))
                for a, s in (("level", -std(LV) + .5 * rng.normal(size=M.shape)), ("habit", hs), ("dispute", z)):
                    R[a].append(np.mean([three(crank(s[fold == k]), *q[k]) for k in range(5)], 0))
            print(f"world: {name}")
            for a, x in R.items():
                x = np.array(x); print(f"   knows {a:8s} level {show(x[:, 0])}  habit {show(x[:, 1])}  remainder {show(x[:, 2])}", flush=True)
else:
    CFG, PR, cnt, lev = N["fit"](N["lab"]); obs = [np.stack([cnt[f] for f in t]) for t in N["lab"]]
    for ratio_name, tau in (("none", 0), ("tau 0.10", .1), ("tau 0.20", .2), ("tau 0.50", .5)):
        R = {"level": [], "dispute": [], "half": []}; rat = []
        for _ in range(ND):
            acc = {a: [] for a in R}
            for c in obs:
                n = c.sum(2)[:, 0]; s = c @ lev; x = c.copy(); G = rng.normal(size=s.shape)
                for j in range(7):
                    for a, b in set(zip(n, s[:, j])):
                        ii = np.flatnonzero((n == a) & (s[:, j] == b)); g = np.flatnonzero(CFG[a] @ lev == b); p = PR[j][a][g]
                        ss = CFG[a][g] @ lev ** 2 - b ** 2 / a
                        e = tau * G[ii, j][:, None] * ss; w = p * np.exp(e - e.max(1, keepdims=True)); w /= w.sum(1, keepdims=True)
                        x[ii, j] = CFG[a][g[(w.cumsum(1) < rng.random((len(ii), 1))).sum(1).clip(0, len(g) - 1)]]
                        if _ == 0:
                            sd = np.sqrt(ss / a); hi = p * np.exp(tau * (ss - ss.max())); lo = p * np.exp(-tau * ss)
                            rat.append((len(ii), hi @ sd / hi.sum(), lo @ sd / lo.sum()))
                mu = s / n[:, None]; d = np.sqrt(np.maximum((x @ lev ** 2) / n[:, None] - mu ** 2, 0))
                r = crank(d); rb = strat_mean(r, L["strata_ordinal"](mu, n)); lv = std_ = (mu - mu.mean(0)) / mu.std(0)
                bd = (mu - lev[0]) * (lev[-1] - mu); bd = (bd - bd.mean(0)) / bd.std(0)
                for a, sg in (("level", bd + .5 * rng.normal(size=mu.shape)), ("dispute", G), ("half", bd + .5 * G)):
                    acc[a].append(parts(crank(sg), r, rb))
            for a in R:
                R[a].append(np.mean(acc[a], 0))
        rat = np.array(rat); print(f"LIDC, planted disputes {ratio_name} (SD ratio {(rat[:, 0] @ rat[:, 1]) / (rat[:, 0] @ rat[:, 2]):.2f})")
        for a, x in R.items():
            x = np.array(x); print(f"   knows {a:8s} level {show(x[:, 0])}  within {show(x[:, 1])}", flush=True)
