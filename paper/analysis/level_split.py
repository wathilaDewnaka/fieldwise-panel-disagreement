"""Exact level split of Spearman's rho (scoring of stored predictions only).

Nothing is trained or fitted here: no network, no ridge, no curve. The inputs are the
stored test predictions of the paper's arms and the readers' recorded values.

PROTOCOL, fixed before the first run and reported whatever it shows. Post hoc: added
after the main results.

Split    Within a test fold and field, items with the same number of readers and the same
         panel mean form a stratum (ordinal cohorts). On Chaksu the values are continuous:
         within each camera, items sorted by level are cut into strata of 8.
         With centred ranks s (method) and r (disagreement) and r_bar the stratum mean of r,
             rho = sum(s r_bar)/den + sum(s (r - r_bar))/den = rho_level + rho_within.
         rho_level is exactly the mean rho after permuting the disagreement among items of
         the same level, so rho_within has expectation 0 when a method knows only the level.
Ceiling  a method that ranks the disagreement perfectly gets sum(r_bar^2)/sum(r^2) from the
         level and the rest within it.
Test     one-sided p from 2000 within-stratum permutations; 95% intervals from the
         fold-stratified, patient-clustered bootstrap (1000 draws, strata held fixed).
Means    over fields, folds and seeds, as for the primary metric.
AbsSD    Chaksu size fields also scored against the camera-normalised absolute SD (the
         coefficient of variation times the camera-normalised level).

All1377  on LIDC-IDRI the split is repeated on all 1377 nodules: each fold's test nodules plus
         the undecided (median malignancy 3) nodules of the same test patients.
Checks   LS_BIN=4 and LS_BIN=16 repeat the Chaksu split with other stratum sizes.

    python level_split.py [LIDC] [Chaksu] [LNDb]      (CPU, scoring only; under a minute each)
"""
ROOT = __import__("pathlib").Path(__file__).resolve().parents[2].as_posix()
import sys, os, glob
HERE = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(HERE, "level_aware.py"), encoding="utf8").read()
G = {"__file__": os.path.join(HERE, "level_aware.py"), "__name__": "la"}
exec(compile(src[:src.index("\nout = {}")], "la", "exec"), G)
os.chdir(ROOT)
import numpy as np
from pathlib import Path
from scipy.stats import rankdata
fields, boots_for, ci = G["fields"], G["boots_for"], G["ci"]
PROC, W, DIRS, EXT = G["PROC"], G["W"], G["DIRS"], G["EXT"]
NB, NPERM, BIN = 1000, 2000, int(os.environ.get("LS_BIN", 8))
PARTS = sys.argv[1:] or ["LIDC", "Chaksu", "LNDb"]
ARMS = ["H_fld", "P_emd", "D_reg", "B_kl", "C_emd", "A_cls", "R_rr", "U_edl", "H_fldp", "H_disp"]


def crank(M):
    r = rankdata(M, axis=0)
    return r - r.mean(0)


def strata_ordinal(L, n):
    """(N, P) stratum ids: same reader count and same panel mean."""
    out = np.zeros(L.shape, int)
    for j in range(L.shape[1]):
        out[:, j] = np.unique(np.c_[n, np.round(L[:, j], 4)], axis=0, return_inverse=True)[1].ravel()
    return out


def strata_binned(L, cam):
    out = np.zeros(L.shape, int)
    for j in range(L.shape[1]):
        nxt = 0
        for c in np.unique(cam):
            ix = np.flatnonzero(cam == c); ix = ix[np.argsort(L[ix, j], kind="stable")]
            m = max(1, len(ix) // BIN)
            out[ix, j] = nxt + np.minimum(np.arange(len(ix)) // BIN, m - 1); nxt += m
    return out


def strat_mean(r, st):
    out = np.zeros_like(r)
    for j in range(r.shape[1]):
        c = np.bincount(st[:, j]); out[:, j] = (np.bincount(st[:, j], r[:, j]) / np.maximum(c, 1))[st[:, j]]
    return out


def permuted(r, st, rng):
    out = np.empty_like(r)
    for j in range(r.shape[1]):
        a = np.argsort(st[:, j], kind="stable"); b = np.lexsort((rng.random(len(r)), st[:, j]))
        out[a, j] = r[b, j]
    return out


def parts(s, r, rb):
    """(rho_level, rho_within), mean over fields; constant columns skipped."""
    s = s - s.mean(0); r0 = r - r.mean(0)
    den = np.sqrt((s ** 2).sum(0) * (r0 ** 2).sum(0)); ok = den > 0
    if not ok.any():
        return np.nan, np.nan
    return float(((s * rb).sum(0)[ok] / den[ok]).mean()), float(((s * (r - rb)).sum(0)[ok] / den[ok]).mean())


def parts_boot(s, r, rb, C):
    """parts() on every bootstrap draw at once; C[b, i] = times item i is drawn."""
    n = C.sum(1, keepdims=True)
    S1, R1 = C @ s, C @ r
    B1, E1 = C @ rb, C @ (r - rb)
    den = np.sqrt((C @ s ** 2 - S1 ** 2 / n) * (C @ r ** 2 - R1 ** 2 / n))
    with np.errstate(all="ignore"):
        lv = np.where(den > 1e-9, (C @ (s * rb) - S1 * B1 / n) / den, np.nan)
        wi = np.where(den > 1e-9, (C @ (s * (r - rb)) - S1 * E1 / n) / den, np.nan)
    return np.c_[np.nanmean(lv, 1), np.nanmean(wi, 1)]


def run(name, folds):
    """folds: list of dicts(D, st, cl, preds={arm: [pred per network]})."""
    arms = [a for a in ARMS if all(a in f["preds"] for f in folds)]
    rng = np.random.default_rng(11); nf = len(folds)
    pt = {a: np.zeros(2) for a in arms}; bt = {a: np.zeros((NB, 2)) for a in arms}
    nul = {a: np.zeros(NPERM) for a in arms}; ceil = []; single = []
    for f in folds:
        r = crank(f["D"]); rb = strat_mean(r, f["st"])
        ok = (r ** 2).sum(0) > 0
        ceil.append(np.mean((rb ** 2).sum(0)[ok] / (r ** 2).sum(0)[ok]))
        single.append(np.mean([np.mean(np.bincount(f["st"][:, j])[f["st"][:, j]] == 1) for j in range(r.shape[1])]))
        Sr = {a: [crank(p) for p in f["preds"][a]] for a in arms}
        C = np.stack([np.bincount(b, minlength=len(r)) for b in boots_for(f["cl"], rng, NB)]).astype(float)
        for a in arms:
            w = 1 / (nf * len(Sr[a]))
            for s in Sr[a]:
                pt[a] += np.array(parts(s, r, rb)) * w
                bt[a] += parts_boot(s, r, rb, C) * w
        E = np.stack([permuted(r, f["st"], rng) - rb for _ in range(NPERM)])
        for a in arms:
            for s in Sr[a]:
                den = np.sqrt((s ** 2).sum(0) * (r ** 2).sum(0)); o = den > 0
                if o.any():
                    nul[a] += (np.einsum("np,inp->ip", s[:, o], E[:, :, o]) / den[o]).mean(1) / (nf * len(Sr[a]))
    print(f"\n=== {name}: ceiling from the level {np.mean(ceil):.3f}, within level {1 - np.mean(ceil):.3f}; "
          f"items alone in their stratum {100 * np.mean(single):.1f}%")
    print("  arm      rho    = level [CI]                 + within level [CI]        p(perm)   Field-disp minus it: level [CI] | within [CI]")
    for a in arms:
        l, w_ = pt[a]; p = (1 + (nul[a] >= w_ - 1e-12).sum()) / (NPERM + 1)
        row = f"  {a:7s} {l + w_:+.3f}  {l:+.3f} {ci(bt[a][:, 0])}  {w_:+.3f} {ci(bt[a][:, 1])}  {p:.4f}"
        if a != "H_fld":
            d = bt["H_fld"] - bt[a]; q = pt["H_fld"] - pt[a]
            row += f"   {q[0]:+.3f} {ci(d[:, 0])} | {q[1]:+.3f} {ci(d[:, 1])}"
        print(row, flush=True)
    return pt


if __name__ == "__main__":
    for coh in [c for c in ("LIDC", "Chaksu") if c in PARTS]:
        files = glob.glob(f"{PROC[coh]}/*.npz")
        ALL = {os.path.basename(p): G["level_and_profile"](p) for p in files}
        if coh == "Chaksu":
            TL, CAM = G["chaksu_true_levels"](files)
        runs = G["load_runs"](coh); seeds = sorted(runs); F, FA = [], []
        for k in range(5):
            c = runs[42][k]["H_fld"]; te = list(c["test_files"])
            D = np.asarray(c["test_d_profile"], float); P = D.shape[1]
            if coh == "LIDC":
                st = strata_ordinal(np.stack([ALL[f][0] for f in te]), np.array([ALL[f][4] for f in te]))
            else:
                L = np.stack([TL[f] for f in te]); st = strata_binned(L, np.array([CAM[f] for f in te]))
            pr = {a: [fields(runs[s][k][a], "test", P) for s in seeds] for a in ARMS if all(a in runs[s][k] for s in seeds)}
            F.append(dict(D=D, st=st, cl=np.asarray(c["test_clusters"]), preds=pr))
            if coh == "Chaksu":
                FA.append(dict(D=D[:, 3:] * L[:, 3:], st=st[:, 3:], cl=F[-1]["cl"], preds={a: [x[:, 3:] for x in v] for a, v in pr.items()}))
        run(coh, F)
        if coh == "LIDC":
            FU = []
            for k, f in enumerate(F):
                c = runs[42][k]["H_fld"]; te = list(c["test_files"]); P = f["D"].shape[1]
                Du = np.asarray(c["s3_d_profile"], float); cu = np.asarray(c["s3_clusters"]); U = []; used = set()
                for i in range(len(Du)):
                    g = next(q for q, v in ALL.items() if q not in used and v[3] < 0 and v[2] == cu[i] and np.allclose(v[1], Du[i], equal_nan=True))
                    used.add(g); U.append(g)
                al = te + U
                pr = {a: [np.r_[fields(runs[s][k][a], "test", P), fields(runs[s][k][a], "s3", P)] for s in seeds] for a in ("H_fld", "P_emd")}
                FU.append(dict(D=np.r_[f["D"], Du], st=strata_ordinal(np.stack([ALL[q][0] for q in al]), np.array([ALL[q][4] for q in al])),
                               cl=np.r_[f["cl"], cu], preds=pr))
            run(f"LIDC, all {sum(len(f['D']) for f in FU)} nodules", FU)
        if coh == "Chaksu":
            run("Chaksu, 7 size fields, coefficient of variation (as in the paper)",
                [dict(f, D=f["D"][:, 3:], st=f["st"][:, 3:], preds={a: [x[:, 3:] for x in v] for a, v in f["preds"].items()}) for f in F])
            run("Chaksu, 7 size fields, camera-normalised absolute SD", FA)
    ext = [W["LIDC"]] + [DIRS["LIDC"][s] for s in (42, 43, 44)]
    if "LNDb" in PARTS and all(Path(d, "external_lndb").exists() for d in ext):
        M = {}
        for d in ext:
            for a, v in EXT.load(Path(d) / "external_lndb").items():
                for k, r in v.items():
                    M.setdefault(a, {}).setdefault(k, r)
        lab = [v for v in (G["level_and_profile"](p) for p in glob.glob(f"{PROC['LNDb']}/*.npz")) if v[3] >= 0]
        r0 = next(iter(M["H_fld"].values())); D = np.asarray(r0["test_d_profile"], float); cl = np.asarray(r0["test_clusters"])
        m = [next(v for v in lab if v[2] == cl[i] and np.allclose(v[1], D[i], equal_nan=True)) for i in range(len(D))]
        st = strata_ordinal(np.stack([v[0] for v in m]), np.array([v[4] for v in m]))
        run("LNDb", [dict(D=D, st=st, cl=cl, preds={a: [fields(r, "test", D.shape[1]) for r in M[a].values()] for a in ARMS if a in M})])
    elif "LNDb" in PARTS:
        print("\nLNDb outputs not found under data/runs/*/external_lndb; LNDb step skipped.")
