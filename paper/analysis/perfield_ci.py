"""Per-field contrasts with intervals: H_fld minus each other arm on every field
(Spearman on that field alone), fold-stratified patient-clustered bootstrap (1000
draws), seeds pooled draw by draw. Reported in the manuscript for DUP's own field
(malignancy; VCDR on Chákṣu)."""
ROOT = __import__("pathlib").Path(__file__).resolve().parents[2].as_posix()
import sys, os
os.chdir(ROOT); sys.path.insert(0, ROOT)
import numpy as np
from scipy.stats import spearmanr
from backend.notebooks.shared import study_results as R
RUNS = ROOT + "/data/runs"
DIRS = {"LIDC": {s: f"{RUNS}/lidc_report_seed{s}" for s in (42, 43, 44)},
        "Chaksu": {42: f"{RUNS}/chaksu_report_seed42", 43: f"{RUNS}/chaksu_report_seeds43_44", 44: f"{RUNS}/chaksu_report_seeds43_44"}}
W = {"LIDC": f"{RUNS}/lidc_report_weight03", "Chaksu": f"{RUNS}/chaksu_report_weight03"}
NAMES = {"LIDC": ["subtlety", "sphericity", "margin", "lobulation", "spiculation", "texture", "malignancy"],
         "Chaksu": ["ACDR", "VCDR", "HCDR", "disc area", "cup area", "rim area", "disc height", "disc width", "cup height", "cup width"]}
NB = 1000
def col(r, P):
    if r.get("test_panel_disp_fields") is not None:
        return np.asarray(r["test_panel_disp_fields"], float)
    return np.repeat(np.asarray(r[f"test_{R.ships(r['arm'])}"], float)[:, None], P, 1)
sp = lambda a, b: spearmanr(a, b)[0]
for coh in ("LIDC", "Chaksu"):
    runs = {}
    for s, d in DIRS[coh].items():
        runs[s] = R.load_run(d, s); wr = R.load_run(W[coh], s)
        for k in runs[s]:
            for a in ("D_reg", "P_emd", "H_disp"):
                if k in wr and a in wr[k]: runs[s][k][a] = wr[k][a]
    rng = np.random.default_rng(0)
    P = len(NAMES[coh]); rivals = ["P_emd", "D_reg"]
    pt = {a: np.zeros(P) for a in rivals + ["H_fld"]}; dr = {a: np.zeros((NB, P)) for a in rivals}
    for k in range(5):
        c = runs[42][k]["H_fld"]; D = np.asarray(c["test_d_profile"], float); cl = np.asarray(c["test_clusters"])
        groups = [np.flatnonzero(cl == u) for u in np.unique(cl)]
        bs = [np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))]) for _ in range(NB)]
        for s in runs:
            H = col(runs[s][k]["H_fld"], P); w = 1 / (5 * len(runs))
            pt["H_fld"] += np.array([sp(H[:, j], D[:, j]) for j in range(P)]) * w
            for a in rivals:
                A = col(runs[s][k][a], P)
                pt[a] += np.array([sp(A[:, j], D[:, j]) for j in range(P)]) * w
                dr[a] += np.array([[sp(H[b, j], D[b, j]) - sp(A[b, j], D[b, j]) for j in range(P)] for b in bs]) * w
    print(f"\n=== {coh}: per field, H_fld minus each arm [95% CI]")
    for j, n in enumerate(NAMES[coh]):
        print(f"  {n:12s} H_fld {pt['H_fld'][j]:.3f}  " + "  ".join(
            f"{a} {pt[a][j]:.3f} diff {pt['H_fld'][j]-pt[a][j]:+.3f} [{np.percentile(dr[a][:, j], 2.5):+.3f}, {np.percentile(dr[a][:, j], 97.5):+.3f}]" for a in rivals))
