"""How firm are the two reader-agreement findings of Section 4.2? (level_heldout.py)

Scores recorded readings and stored predictions. No network or image model is trained.

PROTOCOL, fixed before the first run and reported whatever it shows. Post hoc.

LIDC      (1) the no-dispute comparison repeated on all 1377 nodules (the 871 labelled and the
          506 undecided). (2) Power: disputes of known size are planted. Readers of nodule i on
          field j draw their ratings independently, with category weights multiplied by
          exp(gamma_ij (k - mean)^2), gamma_ij ~ N(0, tau^2): some nodules are harder to agree on
          than others. Given the panel mean this multiplies the probability of a set of ratings
          by exp(gamma_ij * SS), SS its sum of squares about the mean. The no-dispute model is
          refitted to the planted panels, as it would be in practice, and power is the share of
          200 planted draws whose pair-to-pair rho exceeds the 97.5% point of 200 draws from that
          refitted model. Size: ratio of the mean SD at gamma = +tau to that at gamma = -tau.
          (A first version tilted by the SD standardised within each mean, which is not a model
          of independent readers; it also gave no power, and is replaced.)
Chaksu    The five experts are identified. Expert effects are removed: each expert's
          deviation from the panel mean (relative for size fields) is regressed on the levels
          of all ten fields and the camera, and the fitted part is subtracted, so an expert who
          always draws larger cups, or does so more in large discs, no longer creates
          disagreement. Then (1) the pair-to-pair rho at equal level is repeated; (2) the pair
          disagreements are also residualised on all ten levels, their squares and the camera,
          and (3) on the 45 hand-crafted image statistics as well (brightness, contrast,
          sharpness, ...); (4) the level split of the arms is repeated on the panel SD of the
          adjusted readings, and on that SD residualised as in (2) (this last step was added
          after the first run).
Intervals fold-stratified, patient-clustered bootstrap, 1000 draws.
SUPERSEDED for Chaksu by level_sources.py: here the habits are fitted on a panel mean that
          contains the expert's own reading, so an odd reading can pass as a habit.

    python level_robust.py LIDC labelled 0.2      (or: all; tau 0 is the observed-data test)
    python level_robust.py Chaksu
"""
import sys, os
HERE = os.path.dirname(os.path.abspath(__file__)); coh = sys.argv[1]; EXTRA = sys.argv[2:]
src = open(os.path.join(HERE, "level_heldout.py"), encoding="utf8").read()
H = {"__file__": os.path.join(HERE, "level_heldout.py"), "__name__": "lh"}
cut = "\n# ---- held-out readers"
exec(compile(src[:src.index(cut)], "lh", "exec"), H)
import numpy as np, itertools, pickle
sys.argv = [sys.argv[0]] + EXTRA
L, G, F, ALL, rho_f, crank, strat_mean, parts, parts_boot, ci, boots_for, runs, rng = (H[k] for k in
    ("L", "G", "F", "ALL", "rho_f", "crank", "strat_mean", "parts", "parts_boot", "ci", "boots_for", "runs", "rng"))
NB = 1000

if coh == "LIDC":
    sim_src = src[src.index("    from math import factorial"):src.index("    K4 = [np.array")]
    ns = dict(H)
    sim_src = sim_src.replace('TE = [list(runs[42][k]["H_fld"]["test_files"]) for k in range(5)]', "TE = TE0")
    sim_src = sim_src.replace("cnt = {f:", "cnt = CNT or {f:")
    def fit(TE, CNT=None):
        ns["TE0"], ns["CNT"] = TE, CNT; exec("if True:\n" + sim_src, ns)
        return ns["CFG"], ns["PR"], ns["cnt"], ns["lev"]
    lab = [list(runs[42][k]["H_fld"]["test_files"]) for k in range(5)]
    allf = []
    for k in range(5):
        c = runs[42][k]["H_fld"]; Du = np.asarray(c["s3_d_profile"], float); used = set()
        for i, cu in enumerate(c["s3_clusters"]):
            g = next(q for q, v in ALL.items() if q not in used and v[3] < 0 and v[2] == cu and np.allclose(v[1], Du[i], equal_nan=True)); used.add(g)
        allf.append(lab[k] + sorted(used))
    def pair(cf):
        re = []
        for c in cf:
            q = c[c.sum(2)[:, 0] == 4]; Z = (q.cumsum(2)[:, :, :, None] <= np.arange(4)[None, None, None]).sum(2) + 1
            Z = np.take_along_axis(Z, np.argsort(rng.random(Z.shape), 2), 2).astype(float)
            re.append(np.nanmean(rho_f(np.abs(Z[..., 0] - Z[..., 1]), np.abs(Z[..., 2] - Z[..., 3]))))
        return np.mean(re)
    def redraw(obs, CFG, PR, lev, tau):
        out, ratio = [], []
        for c in obs:
            x = c.copy(); m = c.sum(2)[:, 0]; s = c @ lev
            for j in range(7):
                for a, b in set(zip(m, s[:, j])):
                    ii = np.flatnonzero((m == a) & (s[:, j] == b)); g = np.flatnonzero(CFG[a] @ lev == b); p = PR[j][a][g]
                    ss = CFG[a][g] @ lev ** 2 - b ** 2 / a
                    e = tau * rng.normal(size=(len(ii), 1)) * ss; w = p * np.exp(e - e.max(1, keepdims=True)); w /= w.sum(1, keepdims=True)
                    x[ii, j] = CFG[a][g[(w.cumsum(1) < rng.random((len(ii), 1))).sum(1).clip(0, len(g) - 1)]]
                    if tau:
                        hi, lo = p * np.exp(tau * (ss - ss.max())), p * np.exp(-tau * ss); sd = np.sqrt(ss / a)
                        ratio.append((len(ii), (hi / hi.sum()) @ sd, (lo / lo.sum()) @ sd))
            out.append(x)
        r = np.array(ratio) if ratio else None
        return out, (1.0 if r is None else (r[:, 0] @ r[:, 1]) / (r[:, 0] @ r[:, 2]))
    which, tau = sys.argv[1], float(sys.argv[2])
    TE = lab if which == "labelled" else allf
    CFG, PR, cnt, lev = fit(TE); obs = [np.stack([cnt[f] for f in t]) for t in TE]; ND = 200
    def null(P): return np.array([pair(redraw(obs, CFG, P, lev, 0)[0]) for _ in range(ND)])
    if tau == 0:
        o = np.mean([pair(obs) for _ in range(60)]); v = np.array([pair(redraw(obs, CFG, PR, lev, 0)[0]) for _ in range(500)])
        print(f"LIDC {which} ({sum(map(len, TE))} nodules, {sum(int((c.sum(2)[:, 0] == 4).sum()) for c in obs)} with four readers): observed {o:.3f}; no-dispute {v.mean():.3f} [{np.percentile(v, 2.5):.3f}, {np.percentile(v, 97.5):.3f}]; share of draws at or below the observed value {np.mean(v <= o):.3f}")
    else:
        big = [redraw(obs, CFG, PR, lev, tau) for _ in range(3)]; ratio = big[0][1]
        C2 = {f: sum(b[0][k][i] for b in big[:1]) for k, t in enumerate(TE) for i, f in enumerate(t)}
        _, PR2, _, _ = fit(TE, C2); n2 = null(PR2); q = np.percentile(n2, 97.5)
        v = np.array([pair(redraw(obs, CFG, PR, lev, tau)[0]) for _ in range(ND)])
        print(f"LIDC {which} planted tau {tau:.2f} (SD ratio {ratio:.2f}): rho {v.mean():.3f} [{np.percentile(v, 2.5):.3f}, {np.percentile(v, 97.5):.3f}]; refitted no-dispute {n2.mean():.3f}, 97.5% point {q:.3f}; power {np.mean(v > q):.2f}")
else:
    hc = pickle.load(open(os.path.join(HERE, "hc_feats_Chaksu.pkl"), "rb"))
    Y = np.concatenate([f["Y"] for f in F]); fold = np.repeat(np.arange(5), [len(f["Y"]) for f in F])
    # experts in a fixed order
    from pathlib import Path
    from backend.config import paths
    from backend.domains.report_condition import CHAKSU_ATTRS, chaksu_fields
    T = chaksu_fields(Path(paths().chaksu_raw)); fs = [q for f in F for q in f["fs"]]
    uid = [str(np.load(Path(H["PROC"][coh]) / q, allow_pickle=True)["series_uid"]) for q in fs]
    ok = np.array([len(T[u]) == 5 for u in uid]); names = [f"Expert {i}" for i in range(1, 6)]
    Y = np.array([[[float(T[u][e][a]) for a in CHAKSU_ATTRS] for e in names] if g else np.full((5, 10), np.nan) for u, g in zip(uid, ok)])
    assert ok.all(), (~ok).sum()
    cam = np.concatenate([f["cam"] for f in F]); M = Y.mean(1); LV = M.copy()
    for c in np.unique(cam):
        LV[cam == c, 3:] /= np.median(M[cam == c], 0)[3:]
    SC = np.where(np.arange(10) < 3, 1.0, M)                       # ratios: absolute; sizes: relative to the panel mean
    std = lambda X: (X - X.mean(0)) / (X.std(0) + 1e-12)
    dc = np.column_stack([(cam == c).astype(float) for c in np.unique(cam)])
    X1 = np.c_[dc, std(LV)]; E = (Y - M[:, None]) / SC[:, None]
    shift = np.stack([E[:, r].mean(0) for r in range(5)]); print("mean deviation of each expert from the panel, cup area (relative):", np.round(shift[:, 4], 3))
    fitE = np.stack([X1 @ np.linalg.lstsq(X1, E[:, r], rcond=None)[0] for r in range(5)], 1)
    print("share of the experts' deviation variance explained by expert effects, per field:", np.round(1 - ((E - fitE) ** 2).sum((0, 1)) / (E ** 2).sum((0, 1)), 2))
    EA = E - fitE
    X2 = np.c_[X1, std(LV) ** 2]; X3 = np.c_[X2, std(np.stack([hc[q][0] for q in fs]))]
    X3 = X3[:, X3.std(0) + (np.abs(X3).sum(0) > 0) > 0]
    res = lambda D, X: D - X @ np.linalg.lstsq(X, D, rcond=None)[0]
    st = np.concatenate([L["strata_binned"](LV[fold == k], cam[fold == k]) for k in range(5)])
    prs = [(a, b) for a, b in itertools.combinations(itertools.combinations(range(5), 2), 2) if not set(a) & set(b)]
    cl = np.concatenate([f["cl"] for f in F])
    C = [np.stack([np.bincount(b, minlength=(fold == k).sum()) for b in boots_for(cl[fold == k], rng, NB)]).astype(float) for k in range(5)]
    def pairrho(EE, X=None):
        t = np.zeros(2); bt = np.zeros(NB); pf = np.zeros(10)
        D = {a: np.abs(EE[:, a[0]] - EE[:, a[1]]) for a in itertools.combinations(range(5), 2)}
        D = {a: crank(d) if X is None else crank(res(crank(d), X)) for a, d in D.items()}
        for k in range(5):
            m = fold == k
            for a, b in prs:
                for x, r in ((D[a][m], D[b][m]), (D[b][m], D[a][m])):
                    x, r = crank(x), crank(r); rb = strat_mean(r, st[m]); w = 1 / (10 * len(prs))
                    t += np.array(parts(x, r, rb)) * w; bt += parts_boot(x, r, rb, C[k])[:, 1] * w
        return t, bt
    for nm, a in (("as recorded", (E, None)), ("expert effects removed", (EA, None)), ("+ all ten levels, squares, camera", (EA, X2)), ("+ 45 image statistics", (EA, X3))):
        t, bt = pairrho(*a); print(f"  pair-to-pair rho at equal level, {nm:36s} {t[1]:+.3f} {ci(bt)}", flush=True)
    for nm, EE, X in (("as recorded", E, None), ("expert effects removed", EA, None), ("+ all ten levels, squares, camera", EA, X2)):
        d = np.sqrt((EE - EE.mean(1, keepdims=True)).__pow__(2).mean(1)); P = {}
        d = d if X is None else res(crank(d), X)
        for a in ("H_fld", "P_emd", "D_reg", "B_kl", "H_disp", "H_fldp"):
            t, bt = np.zeros(2), np.zeros((NB, 2))
            for k in range(5):
                r = crank(d[fold == k]); rb = strat_mean(r, st[fold == k])
                for s in F[k]["pr"][a]:
                    w = 1 / (5 * len(F[k]["pr"][a])); t += np.array(parts(s, r, rb)) * w; bt += parts_boot(s, r, rb, C[k]) * w
            P[a] = (t, bt)
        print(f"  level split, {nm}:")
        for a, (t, bt) in P.items():
            print(f"    {a:7s} {t.sum():+.3f} = {t[0]:+.3f} + {t[1]:+.3f} {ci(bt[:, 1])}" + ("" if a == "H_fld" else f"   Field-disp minus it, within {P['H_fld'][0][1] - t[1]:+.3f} {ci(P['H_fld'][1][:, 1] - bt[:, 1])}"), flush=True)
