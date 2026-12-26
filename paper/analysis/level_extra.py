"""Level-aware contrasts that need no network (manuscript Section 4.6; Supplementary
Section S3). CPU only; no network is trained or rescored.

  1. the frozen-feature baselines (DINOv2 ViT-B/14 class token; the 45 hand-crafted
     image statistics), each a per-field ridge on the rank-normal target exactly as in
     rev_embed.py / rev_handcrafted.py, scored raw and level-adjusted
  2. Field-disp minus every arm and baseline, raw and level-adjusted (own level), with
     the fold-stratified, patient-clustered bootstrap, seeds pooled
  3. an "all-field" adjustment: the residual of d_ij after a curve in the field's own
     level (cubic) plus the levels of all other fields (linear), with one intercept
     per camera on Chakshu, fitted on train+val

    python level_extra.py            (about 30 min on a laptop CPU)
"""
ROOT = __import__("pathlib").Path(__file__).resolve().parents[2].as_posix()
import sys, os, json, pickle, glob
HERE = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(HERE, "level_aware.py"), encoding="utf8").read()
G = {"__file__": os.path.join(HERE, "level_aware.py"), "__name__": "la"}
exec(compile(src[:src.index("\nout = {}")], "la", "exec"), G)
hc = open(os.path.join(HERE, "rev_handcrafted.py"), encoding="utf8").read()
H = {"__file__": os.path.join(HERE, "rev_handcrafted.py"), "__name__": "hc"}
import io, contextlib
with contextlib.redirect_stdout(io.StringIO()):
    exec(compile(hc[:hc.index('for coh in ("LIDC", "Chaksu"):')], "hc", "exec"), H)
os.chdir(ROOT)
import numpy as np
from pathlib import Path
frho, fields, curve, apply, boots_for, ci = (G[k] for k in ("frho", "fields", "curve", "apply", "boots_for", "ci"))
S, PROC, FOLDS, load_runs = G["S"], G["PROC"], G["FOLDS"], G["load_runs"]
feats, rank_normal, hc_ridge = H["feats"], H["rank_normal"], H["ridge_cv"]
NB = 1000
ARMS = ["H_fld", "P_emd", "D_reg", "B_kl", "C_emd", "A_cls", "R_rr", "U_edl", "H_fldp", "H_disp"]


def allfield_res(Lf, Df, cf, Lt, Dt, ct):
    """d_ij minus a fit on [own level^3, ^2, ^1, other fields' levels, 1, camera dummies]."""
    lv = list(np.unique(cf)); out = np.zeros_like(Dt)
    def X(L, c, j):
        o = np.delete(L, j, 1)
        return np.column_stack([L[:, j] ** 3, L[:, j] ** 2, L[:, j], o, np.ones(len(L))]
                               + [(c == g).astype(float) for g in lv[1:]])
    for j in range(Dt.shape[1]):
        b = np.linalg.lstsq(X(Lf, cf, j), Df[:, j], rcond=None)[0]
        out[:, j] = Dt[:, j] - X(Lt, ct, j) @ b
    return out


for coh in ("LIDC", "Chaksu"):
    df = S.build_manifest(Path(PROC[coh]))
    assign = json.loads(Path(FOLDS[coh]).read_text())["assignment"]
    paths = glob.glob(f"{PROC[coh]}/*.npz")
    ALL = {os.path.basename(p): G["level_and_profile"](p) for p in paths}
    CAM = {f: "all" for f in ALL}
    if coh == "Chaksu":
        TL, CAM = G["chaksu_true_levels"](paths)
        ALL = {f: (TL[f],) + v[1:] for f, v in ALL.items()}
    E = pickle.load(open(os.path.join(HERE, f"emb_dinov2_{coh}.pkl"), "rb"))
    hcache = Path(HERE) / f"hc_feats_{coh}.pkl"
    if hcache.exists():
        HF = pickle.load(open(hcache, "rb"))
    else:
        HF = {}
        for p in paths:
            z = np.load(p, allow_pickle=True)
            if int(z["label"]) >= 0:
                HF[os.path.basename(p)] = (feats(np.asarray(z["image"], float)), np.asarray(z["d_profile"], float))
        pickle.dump(HF, open(hcache, "wb"))
    runs = load_runs(coh); seeds = sorted(runs)
    rng_d, rng_h, rng_b = np.random.default_rng(0), np.random.default_rng(0), np.random.default_rng(7)
    names = ARMS + ["dinov2", "handcrafted"]
    pt = {t: {a: [] for a in names} for t in ("raw", "adj", "all")}
    dd = {t: {a: np.zeros(NB) for a in names} for t in ("raw", "adj", "all")}
    for k in range(5):
        sp = S.make_fold(df, assign, k, 5)
        fit = [f for f in sp["train"] + sp["val"] if ALL[f][3] >= 0]
        c42 = runs[42][k]["H_fld"]; te = list(c42["test_files"])
        Dt = np.stack([ALL[f][1] for f in te]); P = Dt.shape[1]
        Lt = np.stack([ALL[f][0] for f in te]); Lf = np.stack([ALL[f][0] for f in fit]); Df = np.stack([ALL[f][1] for f in fit])
        cf = np.array([CAM[f] for f in fit]); ct = np.array([CAM[f] for f in te])
        RES = Dt - apply(curve(Lf, Df, grp=cf), Lt, ct)
        RALL = allfield_res(Lf, Df, cf, Lt, Dt, ct)
        T = {"raw": Dt, "adj": RES, "all": RALL}
        base = {}
        for nm, feat, rng, lams in (("dinov2", lambda f: E[f], rng_d, 10.0 ** np.arange(0, 7)),
                                    ("handcrafted", lambda f: HF[f][0], rng_h, 10.0 ** np.arange(-2, 5))):
            Xf = np.stack([feat(f) for f in fit]); Xt = np.stack([feat(f) for f in te])
            mu, sd = Xf.mean(0), Xf.std(0) + 1e-9
            Xf = np.c_[(Xf - mu) / sd, np.ones(len(Xf))]; Xt = np.c_[(Xt - mu) / sd, np.ones(len(Xt))]
            Pt = np.zeros_like(Dt)
            for j in range(P):
                ok = np.isfinite(Df[:, j])
                w, _ = hc_ridge(Xf[ok], rank_normal(Df[ok, j], Df[ok, j]), rng, lams=lams)
                Pt[:, j] = Xt @ w
            cl = np.asarray(c42["test_clusters"]); grp = [np.flatnonzero(cl == u) for u in np.unique(cl)]
            _ = [rng.integers(0, len(grp), len(grp)) for _ in range(1000)]   # keep the source scripts' RNG stream
            base[nm] = Pt
        bs = boots_for(np.asarray(c42["test_clusters"]), rng_b, NB)
        def br(F):
            return {t: np.array([frho(F[b], T[t][b]) for b in bs]) for t in T}
        bb = {nm: br(F) for nm, F in base.items()}
        for nm, F in base.items():
            for t in T:
                pt[t][nm].append(frho(F, T[t]))
        w = 1 / (5 * len(seeds))
        for s in seeds:
            Fs = {a: fields(runs[s][k][a], "test", P) for a in ARMS if a in runs[s][k]}
            bh = br(Fs["H_fld"])
            for a, F in Fs.items():
                ba = bh if a == "H_fld" else br(F)
                for t in T:
                    pt[t][a].append(frho(F, T[t]))
                    dd[t][a] += (bh[t] - ba[t]) * w
            for nm in base:
                for t in T:
                    dd[t][nm] += (bh[t] - bb[nm][t]) * w
        print(f"{coh} fold {k} done", flush=True)
    print(f"\n=== {coh}: raw | adjusted (own level) | adjusted (all fields' levels); Field-disp minus each [95% CI]")
    for a in names:
        if not pt["raw"][a]:
            continue
        row = f"  {a:12s}"
        for t in ("raw", "adj", "all"):
            m = np.mean(pt[t][a])
            row += f"  {m:+.3f}" + ("" if a == "H_fld" else f" ({np.mean(pt[t]['H_fld']) - m:+.3f} {ci(dd[t][a])})")
        print(row, flush=True)
