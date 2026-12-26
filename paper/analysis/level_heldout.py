"""Held-out-reader level split, split-panel reliability and a no-dispute simulation.

Scores the stored test predictions and the readers' recorded values. No network or image
model is trained.

PROTOCOL, fixed before the first run and reported whatever it shows. Post hoc.

Held-out  The level split of level_split.py takes the level and the disagreement from the
          same readings. Here they come from different readers. Four-reader LIDC-IDRI
          nodules: two readers give the level (their mean), the other two the disagreement
          (half their absolute difference); 40 random splits per field. Chaksu: three
          experts give the level (camera-normalised mean, strata of 8 within camera), the
          other two the disagreement (SD, or coefficient of variation for size fields); all
          10 splits. Two or three readers give a noisy level, so some level stays inside
          the strata: this version favours the within-level part, whereas the same-panel
          split counts against it. The two bracket it.
Reliability  Spearman correlation between the disagreement of two disjoint reader pairs, per
          field. Spearman-Brown with k = n - 1 (a pair has one degree of freedom, a panel
          of n has n - 1) gives the approximate reliability of the full panel's
          disagreement; its square root approximates the highest rho any method can expect.
No dispute  LIDC-IDRI only. Panels are redrawn as if readers differed by chance alone: each
          nodule keeps its reader count and panel mean on every field, and its ratings are
          drawn from the partial-credit model given that mean (three free category
          parameters per field, conditional maximum likelihood on the ratings; no nodule
          has a dispute of its own). 500 draws. Compared: the ceiling of the level part and
          the pair-to-pair reliability, and Field-disp's held-out within-level part (what the
          noise of a two-reader level alone would give it).
Fundus    Chaksu only. Is a dispute reproducible at equal level? The pair-to-pair correlation
          is split by the panel's mean (strata of 8 within camera). For roughly normal
          readings the differences of disjoint pairs are independent of each other and of the
          panel mean when no image has a dispute of its own, so the within-level part is then
          zero; interval by the clustered bootstrap, p by 1000 shuffles within strata.
Intervals fold-stratified, patient-clustered bootstrap, 1000 draws.

READ WITH level_robust.py. On LIDC-IDRI the pair-to-pair comparison with the no-dispute panels
has no power: planted disputes lower the pair-to-pair rho at a fixed panel mean, and the
recorded value lies below the no-dispute range. It is no evidence for or against a dispute
beyond the level. On Chaksu, most of the within-level pair-to-pair rho comes from systematic
differences between the experts.

    python level_heldout.py LIDC ; python level_heldout.py Chaksu
"""
ROOT = __import__("pathlib").Path(__file__).resolve().parents[2].as_posix()
import sys, os, itertools
HERE = os.path.dirname(os.path.abspath(__file__))
coh = sys.argv[1]
src = open(os.path.join(HERE, "level_split.py"), encoding="utf8").read()
sys.argv = [sys.argv[0]]
L = {"__file__": os.path.join(HERE, "level_split.py"), "__name__": "ls"}
exec(compile(src, "ls", "exec"), L)
import numpy as np, glob
from pathlib import Path
from scipy.optimize import minimize
G = L["G"]; crank, strat_mean, parts, parts_boot, ci = (L[k] for k in ("crank", "strat_mean", "parts", "parts_boot", "ci"))
fields, boots_for, ARMS, PROC = L["fields"], L["boots_for"], L["ARMS"], L["PROC"]
NB = 1000; rng = np.random.default_rng(5)
files = glob.glob(f"{PROC[coh]}/*.npz"); runs = G["load_runs"](coh); seeds = sorted(runs)
ALL = {os.path.basename(p): G["level_and_profile"](p) for p in files}


def rho_f(a, b):
    """per-field Spearman."""
    x, y = crank(a), crank(b)
    with np.errstate(all="ignore"):
        return (x * y).sum(0) / np.sqrt((x ** 2).sum(0) * (y ** 2).sum(0))


def readings(fs):
    """(N, R, P) readings; LIDC-IDRI votes from the stored histograms, Chaksu raw values."""
    if coh == "LIDC":
        out = np.zeros((len(fs), 4, 7))
        for i, f in enumerate(fs):
            c = np.rint(ALL[f][5] * 4).astype(int)
            for j in range(7):
                out[i, :, j] = np.repeat(np.arange(1, 6), c[j])
        return out
    from backend.config import paths
    from backend.domains.report_condition import CHAKSU_ATTRS, chaksu_fields
    T = chaksu_fields(Path(paths().chaksu_raw)); out = np.full((len(fs), 5, 10), np.nan)
    for i, f in enumerate(fs):
        rows = list(T[str(np.load(Path(PROC[coh]) / f, allow_pickle=True)["series_uid"])].values())
        for r, row in enumerate(rows[:5]):
            for j, a in enumerate(CHAKSU_ATTRS):
                try: v = float(row.get(a, ""))
                except ValueError: continue
                if np.isfinite(v) and v > 0: out[i, r, j] = v
    return out


def disp2(a, b):
    d = np.abs(a - b) / 2
    if coh == "Chaksu":
        d = d.copy(); d[:, 3:] /= ((a + b) / 2)[:, 3:]
    return d


F = []
for k in range(5):
    c = runs[42][k]["H_fld"]; te = list(c["test_files"]); cl = np.asarray(c["test_clusters"])
    P = np.asarray(c["test_d_profile"]).shape[1]
    if coh == "LIDC":
        keep = np.array([ALL[f][4] == 4 for f in te])
    else:
        Y0 = readings(te); keep = np.isfinite(Y0).all((1, 2))
    fs = [f for f, q in zip(te, keep) if q]
    Y = readings(fs)
    pr = {a: [crank(fields(runs[s][k][a], "test", P)[keep]) for s in seeds] for a in ARMS}
    F.append(dict(Y=Y, cl=cl[keep], pr=pr, fs=fs))
N = sum(len(f["fs"]) for f in F)
if coh == "Chaksu":
    CAM = G["chaksu_true_levels"](files)[1]
    for f in F:
        f["cam"] = np.array([CAM[q] for q in f["fs"]])
    cams = np.concatenate([f["cam"] for f in F]); M = np.concatenate([f["Y"].mean(1) for f in F])
    MED = {c: np.median(M[cams == c], 0) for c in np.unique(cams)}

# ---- held-out readers
pt = {a: np.zeros(2) for a in ARMS}; bt = {a: np.zeros((NB, 2)) for a in ARMS}
rel, nsp = [], 40 if coh == "LIDC" else 10
for f in F:
    Y = f["Y"]; C = np.stack([np.bincount(b, minlength=len(Y)) for b in boots_for(f["cl"], rng, NB)]).astype(float)
    if coh == "LIDC":
        sp = []
        for _ in range(nsp):
            Z = np.take_along_axis(Y, np.argsort(rng.random(Y.shape), 1), 1)   # readers in random order, per field
            sp.append((np.unique, Z[:, :2].mean(1), disp2(Z[:, 2], Z[:, 3]), disp2(Z[:, 0], Z[:, 1])))
    else:
        sp = []
        for b in itertools.combinations(range(5), 2):
            a = [r for r in range(5) if r not in b]; lv = Y[:, a].mean(1)
            for c in MED:
                lv[f["cam"] == c, 3:] /= MED[c][3:]
            sp.append((None, lv, disp2(Y[:, b[0]], Y[:, b[1]]), None))
        for b, a in itertools.combinations(itertools.combinations(range(5), 2), 2):
            if not set(a) & set(b):
                rel.append(rho_f(disp2(Y[:, a[0]], Y[:, a[1]]), disp2(Y[:, b[0]], Y[:, b[1]])))
    for _, lv, dB, dA in sp:
        st = L["strata_ordinal"](lv, np.full(len(lv), 4)) if coh == "LIDC" else L["strata_binned"](lv, f["cam"])
        r = crank(dB); rb = strat_mean(r, st)
        if dA is not None:
            rel.append(rho_f(dA, dB))
        w = 1 / (5 * len(sp) * len(seeds))
        for a in ARMS:
            for s in f["pr"][a]:
                pt[a] += np.array(parts(s, r, rb)) * w; bt[a] += parts_boot(s, r, rb, C) * w
print(f"\n=== {coh}: held-out-reader level split, {N} items; rho = level [CI] + within [CI]; Field-disp minus it: within [CI]")
for a in ARMS:
    print(f"  {a:7s} {pt[a].sum():+.3f} = {pt[a][0]:+.3f} {ci(bt[a][:, 0])} + {pt[a][1]:+.3f} {ci(bt[a][:, 1])}"
          + ("" if a == "H_fld" else f"   {pt['H_fld'][1] - pt[a][1]:+.3f} {ci(bt['H_fld'][:, 1] - bt[a][:, 1])}"))
n = 4 if coh == "LIDC" else 5
R1 = np.mean(rel, 0); R = lambda r: (n - 1) * r / (1 + (n - 2) * r)
print(f"\n=== {coh}: pair-to-pair reliability per field {np.round(R1, 3)} mean {R1.mean():.3f}")
print(f"  full panel (Spearman-Brown, k={n - 1}) {np.round(R(R1), 3)} mean {R(R1).mean():.3f}; highest expected rho {np.round(np.sqrt(np.clip(R(R1), 0, 1)), 3)} mean {np.sqrt(np.clip(R(R1), 0, 1)).mean():.3f}")
print(f"  Field-disp per field on these items {np.round(np.mean([rho_f(s, np.stack([ALL[q][1] for q in f['fs']])) for f in F for s in f['pr']['H_fld']], 0), 3)}")

# ---- no-dispute simulation
if coh == "LIDC":
    from math import factorial
    CFG = {m: np.array([c for c in itertools.product(range(m + 1), repeat=5) if sum(c) == m]) for m in (3, 4)}
    lm = {m: np.log([factorial(m) / np.prod([factorial(int(x)) for x in c]) for c in CFG[m]]) for m in CFG}
    TE = [list(runs[42][k]["H_fld"]["test_files"]) for k in range(5)]
    allf = [f for t in TE for f in t]
    cnt = {f: np.rint(ALL[f][5] * ALL[f][4]).astype(int) for f in allf}
    lev = np.arange(1, 6); idx = {m: {tuple(c): i for i, c in enumerate(CFG[m])} for m in CFG}
    PR = {}
    for j in range(7):
        ob = {m: np.bincount([idx[m][tuple(cnt[f][j])] for f in allf if ALL[f][4] == m], minlength=len(CFG[m])) for m in CFG}
        def probs(th):
            w = np.array([0, th[0], th[1], th[2], 0.0]); o = {}
            for m in CFG:
                l = lm[m] + CFG[m] @ w; s = CFG[m] @ lev; q = np.zeros(len(l))
                for v in np.unique(s):
                    e = np.exp(l[s == v] - l[s == v].max()); q[s == v] = e / e.sum()
                o[m] = q
            return o
        nll = lambda th: -sum((ob[m] * np.log(np.clip(probs(th)[m], 1e-300, 1))).sum() for m in CFG)
        PR[j] = probs(minimize(nll, np.zeros(3), method="BFGS").x)
    K4 = [np.array([ALL[q][4] == 4 for q in t]) for t in TE]
    def score(cf):
        """cf: per fold (N, 7, 5) counts -> (level ceiling, pair-to-pair rho on four-reader nodules)."""
        ce, re, he = [], [], []
        for t, c in zip(TE, cf):
            m = c.sum(2); mu = (c @ lev) / m; sd = np.sqrt(np.maximum((c @ lev ** 2) / m - mu ** 2, 0))
            sc = crank(np.round(sd, 9)); rb = strat_mean(sc, L["strata_ordinal"](mu, m[:, 0]))
            ce.append(((rb ** 2).sum(0) / (sc ** 2).sum(0)).mean())
            q = c[m[:, 0] == 4]; Z = np.stack([[np.repeat(lev, x) for x in y] for y in q]).transpose(0, 2, 1).astype(float)
            Z = np.take_along_axis(Z, np.argsort(rng.random(Z.shape), 1), 1)
            re.append(np.nanmean(rho_f(np.abs(Z[:, 0] - Z[:, 1]), np.abs(Z[:, 2] - Z[:, 3]))))
            r = crank(np.abs(Z[:, 2] - Z[:, 3])); rb = strat_mean(r, L["strata_ordinal"](Z[:, :2].mean(1), np.full(len(Z), 4)))
            he.append(np.mean([parts(x, r, rb)[1] for x in HF[len(he)]]))
        return np.mean(ce), np.mean(re), np.mean(he)
    HF = [f["pr"]["H_fld"] for f in F]
    assert all(list(np.array(t)[k]) == f["fs"] for t, k, f in zip(TE, K4, F))
    obs = [np.stack([cnt[f] for f in t]) for t in TE]
    o = np.mean([score(obs) for _ in range(40)], 0); sim = []
    CS = {m: CFG[m] @ lev for m in CFG}
    pool = {(m, j, v): (np.flatnonzero(CS[m] == v), PR[j][m][CS[m] == v]) for m in CFG for j in range(7) for v in np.unique(CS[m])}
    for _ in range(500):
        cf = []
        for c in obs:
            x = c.copy(); m = c.sum(2)[:, 0]; s = c @ lev
            for j in range(7):
                for key in {(a, b) for a, b in zip(m, s[:, j])}:
                    ii = np.flatnonzero((m == key[0]) & (s[:, j] == key[1])); g, p = pool[(key[0], j, key[1])]
                    x[ii, j] = CFG[key[0]][rng.choice(g, len(ii), p=p)]
            cf.append(x)
        sim.append(score(cf))
    sim = np.array(sim)
    for nm, i in (("ceiling of the level part", 0), ("pair-to-pair rho", 1), ("Field-disp held-out within-level part", 2)):
        print(f"  no-dispute panels, {nm}: observed {o[i]:.3f}; simulated {sim[:, i].mean():.3f} [{np.percentile(sim[:, i], 2.5):.3f}, {np.percentile(sim[:, i], 97.5):.3f}]")
else:
    w0, wb, nl, lv0 = 0.0, np.zeros(NB), np.zeros(1000), 0.0
    for f in F:
        Y = f["Y"]; lv = Y.mean(1)
        for c in MED:
            lv[f["cam"] == c, 3:] /= MED[c][3:]
        st = L["strata_binned"](lv, f["cam"]); C = np.stack([np.bincount(b, minlength=len(Y)) for b in boots_for(f["cl"], rng, NB)]).astype(float)
        prs = [(a, b) for a, b in itertools.permutations(itertools.combinations(range(5), 2), 2) if not set(a) & set(b)]
        w = 1 / (5 * len(prs)); num = 0
        for a, b in prs:
            x, r = crank(disp2(Y[:, a[0]], Y[:, a[1]])), crank(disp2(Y[:, b[0]], Y[:, b[1]])); rb = strat_mean(r, st)
            q = parts(x, r, rb); lv0 += q[0] * w; w0 += q[1] * w; wb += parts_boot(x, r, rb, C)[:, 1] * w
        # one shuffle of whole images' dispute between the members of a stratum, shared by the pairs
        X = {a: crank(disp2(Y[:, a[0]], Y[:, a[1]])) for a in itertools.combinations(range(5), 2)}
        E = {a: X[a] - strat_mean(X[a], st) for a in X}; den = {a: np.sqrt((X[a] ** 2).sum(0)) for a in X}
        for i in range(1000):
            u = rng.random(len(Y)); pi = np.empty((len(Y), 10), int)
            for j in range(10):
                pi[np.argsort(st[:, j], kind="stable"), j] = np.lexsort((u, st[:, j]))
            Pm = {a: np.take_along_axis(E[a], pi, 0) for a in E}
            nl[i] += np.mean([((X[a] * Pm[b]).sum(0) / (den[a] * den[b])).mean() for a, b in prs]) / 5
    print(f"  pair-to-pair rho split by the panel's level: level {lv0:+.3f}, within {w0:+.3f} {ci(wb)}, p {(1 + (nl >= w0).sum()) / 1001:.3f}")
