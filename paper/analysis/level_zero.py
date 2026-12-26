"""Each arm's level-adjusted rho with its own 95% interval (against zero), under the
own-level and the all-field adjustment of Section 3.5.5. Scoring of the stored test
predictions; no network or image baseline is trained. The adjustment curves are those of
level_aware.py (own level) and level_extra.py (all fields' levels).

    python level_zero.py LIDC ; python level_zero.py Chaksu
"""
ROOT = __import__("pathlib").Path(__file__).resolve().parents[2].as_posix()
import sys, os, json, glob
HERE = os.path.dirname(os.path.abspath(__file__))
def head(name, stop):
    src = open(os.path.join(HERE, name), encoding="utf8").read()
    return src[:src.index(stop)]
G = {"__file__": os.path.join(HERE, "level_aware.py"), "__name__": "la"}
exec(compile(head("level_aware.py", "\nout = {}"), "la", "exec"), G)
os.chdir(ROOT)
import numpy as np
from pathlib import Path
src = open(os.path.join(HERE, "level_extra.py"), encoding="utf8").read()
exec(src[src.index("def allfield_res"):src.index('\nfor coh in ("LIDC", "Chaksu")')])
frho, fields, S = G["frho"], G["fields"], G["S"]
from scipy.stats import rankdata
def cr(M):
    r = rankdata(M, axis=0); return r - r.mean(0)
def rho(s, r):
    """mean over fields of Pearson on centred ranks; constant columns skipped (= frho)."""
    den = np.sqrt((s ** 2).sum(0) * (r ** 2).sum(0)); ok = den > 0
    return float(((s * r).sum(0)[ok] / den[ok]).mean()) if ok.any() else np.nan
ARMS = ["H_fld", "P_emd", "D_reg", "B_kl", "C_emd", "A_cls", "R_rr", "U_edl", "H_fldp", "H_disp"]; NB = 1000
coh = sys.argv[1]
df = S.build_manifest(Path(G["PROC"][coh])); assign = json.loads(Path(G["FOLDS"][coh]).read_text())["assignment"]
files = glob.glob(f"{G['PROC'][coh]}/*.npz"); ALL = {os.path.basename(p): G["level_and_profile"](p) for p in files}
CAM = {f: "all" for f in ALL}
if coh == "Chaksu":
    TL, CAM = G["chaksu_true_levels"](files); ALL = {f: (TL[f],) + v[1:] for f, v in ALL.items()}
runs = G["load_runs"](coh); seeds = sorted(runs); rng = np.random.default_rng(7)
pt = {a: np.zeros(2) for a in ARMS}; bt = {a: np.zeros((NB, 2)) for a in ARMS}
for k in range(5):
    sp = S.make_fold(df, assign, k, 5); fit = [f for f in sp["train"] + sp["val"] if ALL[f][3] >= 0]
    c = runs[42][k]["H_fld"]; te = list(c["test_files"])
    st = lambda i, fs: np.stack([ALL[f][i] for f in fs])
    Dt, Lt, Lf, Df = st(1, te), st(0, te), st(0, fit), st(1, fit)
    cf, ct = np.array([CAM[f] for f in fit]), np.array([CAM[f] for f in te])
    T = [Dt - G["apply"](G["curve"](Lf, Df, grp=cf), Lt, ct), allfield_res(Lf, Df, cf, Lt, Dt, ct)]
    bs = G["boots_for"](np.asarray(c["test_clusters"]), rng, NB)
    RT = [[cr(t[b]) for t in T] for b in bs]                 # ranks of the targets, shared by the arms
    for a in ARMS:
        for s in seeds:
            F = fields(runs[s][k][a], "test", Dt.shape[1]); w = 1 / (5 * len(seeds))
            pt[a] += np.array([frho(F, t) for t in T]) * w
            Fb = [cr(F[b]) for b in bs]; bt[a] += np.array([[rho(x, r) for r in q] for x, q in zip(Fb, RT)]) * w
print(f"=== {coh}: own-level adjusted | all fields' levels adjusted; [95% CI]")
for a in ARMS:
    print(f"  {a:7s} " + "   ".join(f"{pt[a][i]:+.3f} {G['ci'](bt[a][:, i])}" for i in range(2)), flush=True)
