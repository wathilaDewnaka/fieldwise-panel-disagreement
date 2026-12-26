"""Network-predicted level, step 2 (CPU, no weights needed): the level read from the
rating histograms predicted by the fine-tuned seed-42 LIDC-IDRI networks (P_emd; H_fld's
auxiliary heads), mapped to expected disagreement by the train+val curve g_j of
level_aware.py, against H_fld's dispersion outputs at the same seed. Raw and level-
adjusted per-field rho, fold-stratified patient-clustered bootstrap (1000 draws).
Reads paper/predictions/lidc_network_levels_s42.npz (from network_level_infer.py).

    python network_level.py
"""
import sys, os, json, glob
ROOT = __import__("pathlib").Path(__file__).resolve().parents[2].as_posix(); os.chdir(ROOT); sys.path.insert(0, ROOT)
import numpy as np
from scipy.stats import rankdata, norm
from pathlib import Path
from backend.notebooks.shared import study_results as R
from backend.domains import field_levels as FL
from field_disagreement import splits as S
def frho(S_, D):
    rs = rankdata(S_, axis=0); rd = rankdata(D, axis=0)
    rs = rs - rs.mean(0); rd = rd - rd.mean(0)
    den = np.sqrt((rs ** 2).sum(0) * (rd ** 2).sum(0)); ok = den > 0
    return float(np.mean((rs * rd).sum(0)[ok] / den[ok])) if ok.any() else np.nan


def design(x, grp, levels, deg=3):
    cols = [x ** d for d in range(deg, 0, -1)] + [np.ones_like(x)]
    return np.stack(cols + [(grp == g).astype(float) for g in levels[1:]], 1)


def fit_apply(Lf, Df, gf, Lt, gt):
    lv = list(np.unique(gf))
    out = []
    for j in range(Df.shape[1]):
        c = np.linalg.lstsq(design(Lf[:, j], gf, lv), Df[:, j], rcond=None)[0]
        out.append(design(Lt[:, j], gt, lv) @ c)
    return np.stack(out, 1)



NB = 1000
PROC = "data/processed/lidc_report"
df = S.build_manifest(Path(PROC))
assign = json.loads(Path("configs/folds/folds_lidc.json").read_text())["assignment"]
files = glob.glob(f"{PROC}/*.npz")
LVL = FL.histogram_levels(files); CAM = {f: "all" for f in LVL}
PROF = {os.path.basename(p): np.asarray(np.load(p, allow_pickle=True)["d_profile"], float) for p in files}
LAB = {os.path.basename(p): int(np.load(p, allow_pickle=True)["label"]) for p in files}
H = R.load_run(f"data/runs/lidc_report_seed42", 42)
W = R.load_run(f"data/runs/lidc_report_weight03", 42)
NET = np.load("paper/predictions/lidc_network_levels_s42.npz")
names = ["Hfld_level", "Pemd_level", "true_level_curve"]
pt = {n: [0.0, 0.0] for n in names + ["Hfld", "Pemd"]}
diff = {n: np.zeros((NB, 2)) for n in ("Hfld_level", "Pemd_level", "Pemd")}
lvl_err = []
for k in range(5):
    spl = S.make_fold(df, assign, k, 5)
    fit = [f for f in spl["train"] + spl["val"] if LAB[f] >= 0]
    Lf = np.stack([LVL[f] for f in fit]); Df = np.stack([PROF[f] for f in fit]); gf = np.array(["all"] * len(fit))
    h = H[k]["H_fld"]; te = list(h["test_files"]); gt = np.array(["all"] * len(te))
    Dt = np.stack([PROF[f] for f in te]); Lt = np.stack([LVL[f] for f in te])
    RES = Dt - fit_apply(Lf, Df, gf, Lt, gt)
    cl = np.asarray(h["test_clusters"])
    Pm = (W[k] if "P_emd" in W[k] else H[k])["P_emd"]
    pos = {f: i for i, f in enumerate(Pm["test_files"])}
    sig = {"Hfld": np.asarray(h["test_panel_disp_fields"], float),
           "Pemd": np.asarray(Pm["test_panel_disp_fields"], float)[[pos[f] for f in te]],
           "true_level_curve": fit_apply(Lf, Df, gf, Lt, gt)}
    for a, nm in (("H_fld", "Hfld_level"), ("P_emd", "Pemd_level")):
        fl = list(NET[f"{a}_{k}_files"]); p2 = {f: i for i, f in enumerate(fl)}
        Lhat = NET[f"{a}_{k}_level"][[p2[f] for f in te]]
        sig[nm] = fit_apply(Lf, Df, gf, Lhat, gt)
        if a == "P_emd":
            from scipy.stats import spearmanr
            lvl_err.append([spearmanr(Lhat[:, j], Lt[:, j])[0] for j in range(7)])
    for n, v in sig.items():
        pt[n][0] += frho(v, Dt) / 5; pt[n][1] += frho(v, RES) / 5
    groups = [np.flatnonzero(cl == u) for u in np.unique(cl)]
    r2 = np.random.default_rng(1000 * k + 42)
    for b in range(NB):
        ix = np.concatenate([groups[i] for i in r2.integers(0, len(groups), len(groups))])
        hr, ha = frho(sig["Hfld"][ix], Dt[ix]), frho(sig["Hfld"][ix], RES[ix])
        for n in diff:
            diff[n][b] += np.array([hr - frho(sig[n][ix], Dt[ix]), ha - frho(sig[n][ix], RES[ix])]) / 5
    print("fold", k, "done", flush=True)
print("\nP_emd predicted level vs true level, Spearman per field (mean over folds):",
      np.round(np.mean(lvl_err, 0), 3), "mean", round(float(np.mean(lvl_err)), 3))
for n in pt:
    print(f"{n:18s} raw {pt[n][0]:.3f}  adjusted {pt[n][1]:+.3f}")
ci = lambda x: f"[{np.percentile(x, 2.5):+.3f}, {np.percentile(x, 97.5):+.3f}]"
for n in diff:
    print(f"Field-disp minus {n:12s}: raw {pt['Hfld'][0]-pt[n][0]:+.3f} {ci(diff[n][:,0])}  adjusted {pt['Hfld'][1]-pt[n][1]:+.3f} {ci(diff[n][:,1])}")
