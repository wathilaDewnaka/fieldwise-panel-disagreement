"""Level-aware evaluation (manuscript Section 3.5.5 and the results on disagreement
beyond the rating level). CPU only; no network is trained or rescored.

On a bounded scale the readers' spread is limited by their mean (the field's
"level"), so part of the per-field disagreement d_ij is fixed by the level alone.

  level L_ij      LIDC-IDRI / LNDb: mean of the panel's rating histogram on field j
                  (`opinion_fields`). Chakshu: the panel's mean recorded value, each
                  size field divided by its per-camera median
                  (backend/domains/field_levels.py)
  g_j             cubic polynomial L -> d (on Chakshu plus one intercept per camera),
                  fitted per fold on train+val items
  panel-level     g_j(L_ij) on the test items (reads the test panel: a ceiling)
  image level     g_j(ridge(frozen DINOv2 features -> L_ij)), a level-only baseline
  level-adjusted  per-field Spearman against the residual d_ij - g_j(L_ij)
  independent     LIDC-IDRI four-reader nodules: the four readings of a field are
  readers         split at random into two pairs (40 splits); a quadratic curve fitted
                  on the training nodules predicts one pair's |difference|/2 from the
                  other pair's mean
  all nodules     LIDC-IDRI test items pooled with the undecided (median 3) items of
                  the same test patients, 1377 nodules in all
  LNDb            the LIDC-IDRI networks' external scores; g_j fitted on LNDb itself

Intervals: fold-stratified, patient-clustered bootstrap (1000 draws; 300 for the
independent-reader test), seeds pooled draw by draw, as in ms_subsets.py.
Needs the frozen DINOv2 embeddings cached by rev_embed.py (emb_dinov2_<cohort>.pkl)
and, for LNDb, data/runs/*/external_lndb (not redistributed).

    python level_aware.py            (about 30 min on a laptop CPU)
"""
ROOT = __import__("pathlib").Path(__file__).resolve().parents[2].as_posix()  # repository root
import sys, os, json, pickle, glob
os.chdir(ROOT); sys.path.insert(0, ROOT)
import numpy as np
from pathlib import Path
from scipy.stats import rankdata
from backend.notebooks.shared import study_results as R
from backend.notebooks.shared import study_external as EXT
from field_disagreement import splits as S

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = ROOT + "/data/runs"
PROC = {"LIDC": "data/processed/lidc_report", "Chaksu": "data/processed/chaksu_report",
        "LNDb": "data/processed/lndb_report"}
FOLDS = {"LIDC": "configs/folds/folds_lidc.json", "Chaksu": "configs/folds/folds_chaksu.json"}
DIRS = {"LIDC": {s: f"{RUNS}/lidc_report_seed{s}" for s in (42, 43, 44)},
        "Chaksu": {42: f"{RUNS}/chaksu_report_seed42", 43: f"{RUNS}/chaksu_report_seeds43_44",
                   44: f"{RUNS}/chaksu_report_seeds43_44"}}
W = {"LIDC": f"{RUNS}/lidc_report_weight03", "Chaksu": f"{RUNS}/chaksu_report_weight03"}
ARMS = ["H_fld", "P_emd", "D_reg", "B_kl", "C_emd", "A_cls", "R_rr", "U_edl", "H_fldp", "H_disp"]
NB, NB_IND, N_SPLITS = 1000, 300, 40


def frho(S_, D):
    """mean over fields of Spearman(S[:, j], D[:, j]); constant columns skipped."""
    rs = rankdata(S_, axis=0); rd = rankdata(D, axis=0)
    rs = rs - rs.mean(0); rd = rd - rd.mean(0)
    den = np.sqrt((rs ** 2).sum(0) * (rd ** 2).sum(0))
    ok = den > 0
    return float(np.mean((rs * rd).sum(0)[ok] / den[ok])) if ok.any() else np.nan


def fields(r, view, P):
    k = f"{view}_panel_disp_fields"
    if r.get(k) is not None:
        return np.asarray(r[k], float)
    return np.repeat(np.asarray(r[f"{view}_{R.ships(r['arm'])}"], float)[:, None], P, 1)


def level_and_profile(path):
    z = np.load(path, allow_pickle=True)
    H = np.asarray(z["opinion_fields"], float)
    H = H / np.clip(H.sum(1, keepdims=True), 1e-9, None)
    return (H @ np.arange(1, H.shape[1] + 1), np.asarray(z["d_profile"], float), str(z["patient_id"]),
            int(z["label"]), int(z["n_readers"]), H)


def _design(x, grp, levels, deg):
    cols = [x ** d for d in range(deg, 0, -1)] + [np.ones_like(x)]
    cols += [(grp == g).astype(float) for g in levels[1:]]   # one intercept per camera
    return np.stack(cols, 1)


def curve(Lf, Df, deg=3, grp=None):
    """per field: polynomial in the level (+ a camera intercept on Chákṣu), least squares."""
    grp = np.zeros(len(Lf)) if grp is None else np.asarray(grp)
    levels = list(np.unique(grp))
    return [(np.linalg.lstsq(_design(Lf[:, j], grp, levels, deg), Df[:, j], rcond=None)[0], levels, deg)
            for j in range(Df.shape[1])]


def apply(cs, L, grp=None):
    grp = np.zeros(len(L)) if grp is None else np.asarray(grp)
    return np.stack([_design(L[:, j], grp, lv, dg) @ c for j, (c, lv, dg) in enumerate(cs)], 1)


def chaksu_true_levels(files):
    """Chákṣu level = the panel's mean recorded value of each field, camera-normalised
    for the size fields (backend.domains.field_levels), and each image's camera for the
    camera intercepts."""
    from backend.domains.field_levels import chaksu_levels
    cam = {os.path.basename(p): str(np.load(p, allow_pickle=True)["device"]) for p in files}
    return chaksu_levels(files), cam


def ridge_cv(X, y, rng, lams=10.0 ** np.arange(-1, 5)):
    """ridge with the penalty chosen by 5-fold inner CV on squared error (no penalty on the intercept)."""
    def fit(Xa, ya, lam):
        A = Xa.T @ Xa + lam * np.eye(Xa.shape[1]); A[-1, -1] -= lam
        return np.linalg.solve(A, Xa.T @ ya)
    idx = rng.permutation(len(y)); parts = np.array_split(idx, 5)
    errs = [np.mean([np.mean((X[p] @ fit(X[np.setdiff1d(idx, p)], y[np.setdiff1d(idx, p)], lam) - y[p]) ** 2)
                     for p in parts]) for lam in lams]
    return fit(X, y, lams[int(np.argmin(errs))])


def boots_for(clusters, rng, n):
    groups = [np.flatnonzero(clusters == u) for u in np.unique(clusters)]
    return [np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))]) for _ in range(n)]


def ci(d):
    lo, hi = np.percentile(d, [2.5, 97.5])
    return f"[{lo:+.3f}, {hi:+.3f}]"


def load_runs(coh):
    runs = {}
    for s, d in DIRS[coh].items():
        runs[s] = R.load_run(d, s)
        wr = R.load_run(W[coh], s)                     # weight-0.3 retrains take priority
        for k in runs[s]:
            for a in ("D_reg", "P_emd", "H_disp"):
                if k in wr and a in wr[k]:
                    runs[s][k][a] = wr[k][a]
    return runs


out = {}
for coh in [c for c in ("LIDC", "Chaksu") if c in os.environ.get("LA_COHORTS", "LIDC,Chaksu,LNDb")]:
    df = S.build_manifest(Path(PROC[coh]))
    assign = json.loads(Path(FOLDS[coh]).read_text())["assignment"]
    E = pickle.load(open(os.path.join(HERE, f"emb_dinov2_{coh}.pkl"), "rb"))
    ALL = {os.path.basename(p): level_and_profile(p) for p in glob.glob(f"{PROC[coh]}/*.npz")}
    CAM = {f: "all" for f in ALL}
    if coh == "Chaksu":
        TL, CAM = chaksu_true_levels(glob.glob(f"{PROC[coh]}/*.npz"))
        ALL = {f: (TL[f],) + v[1:] for f, v in ALL.items()}
    runs = load_runs(coh)
    seeds = sorted(runs)
    rng = np.random.default_rng(0)
    keys = ARMS + ["panel_level", "image_level"]
    pt = {t: {a: [] for a in keys} for t in ("raw", "adj")}
    dr = {t: {a: np.zeros(NB) for a in keys} for t in ("raw", "adj", "diff_raw", "diff_adj")}
    allpt = {t: {a: [] for a in ("H_fld", "P_emd")} for t in ("raw", "adj")}
    alldr = {t: np.zeros(NB) for t in ("diff_raw", "adj", "diff_adj")}
    ind = {t: [] for t in ("H_fld", "P_emd", "other", "adj")}
    bound = []
    inddr = {t: np.zeros(NB_IND) for t in ("diff_other", "adj", "diff_pemd")}
    for k in range(5):
        spl = S.make_fold(df, assign, k, 5)
        fit = [f for f in spl["train"] + spl["val"] if ALL[f][3] >= 0]
        c42 = runs[42][k]["H_fld"]
        te = list(c42["test_files"])
        Dt = np.stack([ALL[f][1] for f in te]); P = Dt.shape[1]
        assert np.allclose(Dt, np.asarray(c42["test_d_profile"], float), equal_nan=True)
        Lt = np.stack([ALL[f][0] for f in te])
        Lf = np.stack([ALL[f][0] for f in fit]); Df = np.stack([ALL[f][1] for f in fit])
        cf = np.array([CAM[f] for f in fit]); ct = np.array([CAM[f] for f in te])
        g = curve(Lf, Df, grp=cf)
        Gp = apply(g, Lt, ct); RES = Dt - Gp
        Xf = np.stack([E[f] for f in fit]); Xt = np.stack([E[f] for f in te])
        mu, sd = Xf.mean(0), Xf.std(0) + 1e-9
        Xf = np.c_[(Xf - mu) / sd, np.ones(len(Xf))]; Xt = np.c_[(Xt - mu) / sd, np.ones(len(Xt))]
        Lhat = np.stack([np.clip(Xt @ ridge_cv(Xf, Lf[:, j], rng), Lf[:, j].min(), Lf[:, j].max())
                         for j in range(P)], 1)
        Gi = apply(g, Lhat, ct)
        if coh == "LIDC":                                # parameter-free bound (L-1)(5-L), ordinal fields
            bound.append(frho((Lt - 1) * (5 - Lt), Dt))
        bs = boots_for(np.asarray(c42["test_clusters"]), rng, NB)
        base = {"panel_level": Gp, "image_level": Gi}
        bb = {a: (np.array([frho(F[b], Dt[b]) for b in bs]), np.array([frho(F[b], RES[b]) for b in bs]))
              for a, F in base.items()}
        for a, F in base.items():
            pt["raw"][a].append(frho(F, Dt)); pt["adj"][a].append(frho(F, RES))
            dr["raw"][a] += bb[a][0] / 5; dr["adj"][a] += bb[a][1] / 5
        for s in seeds:
            Fs = {a: fields(runs[s][k][a], "test", P) for a in ARMS if a in runs[s][k]}
            bh = (np.array([frho(Fs["H_fld"][b], Dt[b]) for b in bs]), np.array([frho(Fs["H_fld"][b], RES[b]) for b in bs]))
            for a, F in Fs.items():
                pt["raw"][a].append(frho(F, Dt)); pt["adj"][a].append(frho(F, RES))
                ba = bh if a == "H_fld" else (np.array([frho(F[b], Dt[b]) for b in bs]), np.array([frho(F[b], RES[b]) for b in bs]))
                w = 1 / (5 * len(seeds))
                dr["raw"][a] += ba[0] * w; dr["adj"][a] += ba[1] * w
                dr["diff_raw"][a] += (bh[0] - ba[0]) * w; dr["diff_adj"][a] += (bh[1] - ba[1]) * w
            for a in base:
                w = 1 / (5 * len(seeds))
                dr["diff_raw"][a] += (bh[0] - bb[a][0]) * w; dr["diff_adj"][a] += (bh[1] - bb[a][1]) * w

        if coh == "LIDC":
            # ---- all 1377 nodules: test items + the undecided items of the same test patients
            Du = np.asarray(c42["s3_d_profile"], float); cu = list(c42["s3_clusters"])
            und = {f: v for f, v in ALL.items() if v[3] < 0}
            Lu = []
            for i, pid in enumerate(cu):
                m = [f for f, v in und.items() if v[2] == pid and np.allclose(v[1], Du[i], equal_nan=True)]
                assert m, (pid, i)
                Lu.append(ALL[m[0]][0])
            Dall = np.r_[Dt, Du]; RESall = Dall - apply(g, np.r_[Lt, np.stack(Lu)])
            ball = boots_for(np.r_[np.asarray(c42["test_clusters"]), np.asarray(cu)], rng, NB)
            for s in seeds:
                Fa = {}
                for a in ("H_fld", "P_emd"):
                    r = runs[s][k][a]
                    Fa[a] = np.r_[fields(r, "test", P), fields(r, "s3", P)]
                    allpt["raw"][a].append(frho(Fa[a], Dall)); allpt["adj"][a].append(frho(Fa[a], RESall))
                w = 1 / (5 * len(seeds))
                hr = np.array([frho(Fa["H_fld"][b], Dall[b]) for b in ball]); pr = np.array([frho(Fa["P_emd"][b], Dall[b]) for b in ball])
                ha = np.array([frho(Fa["H_fld"][b], RESall[b]) for b in ball]); pa = np.array([frho(Fa["P_emd"][b], RESall[b]) for b in ball])
                alldr["diff_raw"] += (hr - pr) * w; alldr["adj"] += ha * w; alldr["diff_adj"] += (ha - pa) * w

            # ---- independent readers on the four-reader nodules
            def counts(f):
                return np.rint(ALL[f][5] * ALL[f][4]).astype(int)
            def split(f):
                LA, DB = np.zeros(P), np.zeros(P)
                for j, c in enumerate(counts(f)):
                    v = np.repeat(np.arange(1, 6), c); rng.shuffle(v)
                    LA[j] = v[:2].mean(); DB[j] = abs(v[2] - v[3]) / 2
                return LA, DB
            fit4 = [f for f in fit if ALL[f][4] == 4]
            m4 = np.array([ALL[f][4] == 4 for f in te]); te4 = [f for f in te if ALL[f][4] == 4]
            b4 = boots_for(np.asarray(c42["test_clusters"])[m4], rng, NB_IND)
            H4 = [fields(runs[s][k]["H_fld"], "test", P)[m4] for s in seeds]
            P4 = [fields(runs[s][k]["P_emd"], "test", P)[m4] for s in seeds]
            for _ in range(N_SPLITS):
                A_f = [split(f) for f in fit4]; A_t = [split(f) for f in te4]
                LAf = np.stack([x[0] for x in A_f]); DBf = np.stack([x[1] for x in A_f])
                LAt = np.stack([x[0] for x in A_t]); DBt = np.stack([x[1] for x in A_t])
                GO = apply(curve(LAf, DBf, 2), LAt); RO = DBt - GO
                ind["H_fld"].append(np.mean([frho(H, DBt) for H in H4]))
                ind["P_emd"].append(np.mean([frho(H, DBt) for H in P4]))
                ind["other"].append(frho(GO, DBt)); ind["adj"].append(np.mean([frho(H, RO) for H in H4]))
                for i, b in enumerate(b4):
                    h = np.mean([frho(H[b], DBt[b]) for H in H4])
                    w = 1 / (5 * N_SPLITS)
                    inddr["diff_other"][i] += (h - frho(GO[b], DBt[b])) * w
                    inddr["diff_pemd"][i] += (h - np.mean([frho(H[b], DBt[b]) for H in P4])) * w
                    inddr["adj"][i] += np.mean([frho(H[b], RO[b]) for H in H4]) * w
        print(f"{coh} fold {k} done", flush=True)

    print(f"\n=== {coh}: per-field rho (raw) and level-adjusted rho, means over folds (and seeds)")
    print(f"  {'':13s} {'raw':>6s}  {'adjusted [95% CI]':>24s}  {'H_fld minus it: raw':>28s}  {'adjusted':>22s}")
    for a in keys:
        if not pt["raw"][a]:
            continue
        r_, q_ = np.mean(pt["raw"][a]), np.mean(pt["adj"][a])
        dd = "" if a == "H_fld" else f"{np.mean(pt['raw']['H_fld']) - r_:+.3f} {ci(dr['diff_raw'][a])}   {np.mean(pt['adj']['H_fld']) - q_:+.3f} {ci(dr['diff_adj'][a])}"
        print(f"  {a:13s} {r_:6.3f}  {q_:+.3f} {ci(dr['adj'][a])}   {dd}")
    out[coh] = {"pt": pt, "dr": dr}
    if coh == "LIDC":
        print(f"\n  Bound (L-1)(5-L), no fitted parameter, test folds: {np.mean(bound):.3f}")
        print(f"\n  All 1377 nodules: H_fld {np.mean(allpt['raw']['H_fld']):.3f}, P_emd {np.mean(allpt['raw']['P_emd']):.3f}, "
              f"difference {np.mean(allpt['raw']['H_fld']) - np.mean(allpt['raw']['P_emd']):+.3f} {ci(alldr['diff_raw'])}")
        print(f"  level-adjusted: H_fld {np.mean(allpt['adj']['H_fld']):+.3f} {ci(alldr['adj'])}, "
              f"H_fld - P_emd {np.mean(allpt['adj']['H_fld']) - np.mean(allpt['adj']['P_emd']):+.3f} {ci(alldr['diff_adj'])}")
        print(f"\n  Independent readers ({sum(1 for f in ALL.values() if f[3] >= 0 and f[4] == 4)} four-reader nodules, {N_SPLITS} splits):")
        print(f"    H_fld {np.mean(ind['H_fld']):.3f}; P_emd {np.mean(ind['P_emd']):.3f}; level of the other pair {np.mean(ind['other']):.3f}")
        print(f"    H_fld - other pair's level {np.mean(ind['H_fld']) - np.mean(ind['other']):+.3f} {ci(inddr['diff_other'])}")
        print(f"    H_fld - P_emd {np.mean(ind['H_fld']) - np.mean(ind['P_emd']):+.3f} {ci(inddr['diff_pemd'])}")
        print(f"    H_fld beyond the other pair's level {np.mean(ind['adj']):+.3f} {ci(inddr['adj'])}")
        out["LIDC_all"] = {"pt": allpt, "dr": alldr}; out["LIDC_ind"] = {"pt": ind, "dr": inddr}

# ---- LNDb (external): each arm's 15 LIDC-IDRI networks
ext_dirs = [W["LIDC"]] + [DIRS["LIDC"][s] for s in (42, 43, 44)]
if "LNDb" in os.environ.get("LA_COHORTS", "LIDC,Chaksu,LNDb") and all(Path(d, "external_lndb").exists() for d in ext_dirs):
    merged = {}
    for d in ext_dirs:
        for a, v in EXT.load(Path(d) / "external_lndb").items():
            for k, r in v.items():
                merged.setdefault(a, {}).setdefault(k, r)
    ALL = {p: level_and_profile(p) for p in glob.glob(f"{PROC['LNDb']}/*.npz")}
    lab = {p: v for p, v in ALL.items() if v[3] >= 0}
    r0 = next(iter(merged["H_fld"].values()))
    D = np.asarray(r0["test_d_profile"], float); cl = np.asarray(r0["test_clusters"])
    L = []
    for i in range(len(D)):
        m = [v for v in lab.values() if v[2] == cl[i] and np.allclose(v[1], D[i], equal_nan=True)]
        assert m, i
        L.append(m[0][0])
    G = apply(curve(np.stack(L), D), np.stack(L)); RES = D - G
    rng = np.random.default_rng(0); bs = boots_for(cl, rng, NB)
    F = {a: [fields(r, "test", D.shape[1]) for r in v.values()] for a, v in merged.items()}
    for a in F:
        for r in merged[a].values():
            assert np.allclose(np.asarray(r["test_d_profile"], float), D, equal_nan=True)
    bh = np.array([np.mean([frho(x[b], RES[b]) for x in F["H_fld"]]) for b in bs])
    Lm = np.stack(L)
    print(f"\n=== LNDb ({len(D)} nodules): panel-level curve (fitted on LNDb) {frho(G, D):.3f}; "
          f"bound (L-1)(5-L) {frho((Lm - 1) * (5 - Lm), D):.3f}")
    for a in [x for x in ARMS if x in F]:
        r_ = np.mean([frho(x, D) for x in F[a]]); q_ = np.mean([frho(x, RES) for x in F[a]])
        ba = np.array([np.mean([frho(x[b], RES[b]) for x in F[a]]) for b in bs])
        print(f"  {a:7s} {len(F[a]):2d} nets  raw {r_:.3f}  adjusted {q_:+.3f} {ci(ba)}"
              + ("" if a == "H_fld" else f"  H_fld minus it, adjusted {np.mean(bh - ba):+.3f} {ci(bh - ba)}"))
else:
    print("\nLNDb outputs not found under data/runs/*/external_lndb; LNDb step skipped.")

if "LA_COHORTS" not in os.environ:
    pickle.dump(out, open(os.path.join(HERE, "level_aware.pkl"), "wb"))
