"""Is the frozen-feature baseline a fair comparison, and does it add to the network?

Uses the DINOv2 embeddings cached by rev_embed.py and the stored test predictions. No
network is trained; the ridge regressions have a closed-form solution.

PROTOCOL, fixed before the first run and reported whatever it shows. Post hoc.
(a) Same data   rev_embed.py fits the ridge on each fold's training AND validation items,
                while the networks learn from the training items and use validation only to
                select the epoch. The ridge is refitted here on the training items alone.
(b) Together    the mean of the within-fold percentiles of Field-disp and the train-only
                ridge, equal weights, no tuning. Averaging two noisy predictors helps by
                itself, so the control is the same mean for two seeds of Field-disp, and
                the shuffled-panel network joined with the ridge is shown as well.
Scores          per-field rho and its level split (field_disagreement strata as in
                level_split.py). 95% intervals: fold-stratified, patient-clustered
                bootstrap, 1000 draws, ranks and strata held fixed.

    python rev_embed_fair.py LIDC | Chaksu
"""
import sys, os
HERE = os.path.dirname(os.path.abspath(__file__)); coh = sys.argv[1]
src = open(os.path.join(HERE, "level_split.py"), encoding="utf8").read()
L = {"__file__": os.path.join(HERE, "level_split.py"), "__name__": "ls"}
sys.argv = ["x", coh]
exec(compile(src, "ls", "exec"), L)
import json, pickle, glob
import numpy as np
from pathlib import Path
G = L["G"]; S = G["S"]; fields, boots_for, ci, rankdata = L["fields"], L["boots_for"], L["ci"], L["rankdata"]
crank, strat_mean, parts, parts_boot = L["crank"], L["strat_mean"], L["parts"], L["parts_boot"]
hc = open(os.path.join(HERE, "rev_handcrafted.py"), encoding="utf8").read()
H = {"np": np, "rankdata": rankdata}
exec(compile("import numpy as np\nfrom scipy.stats import rankdata, norm\n" + hc[hc.index("def rank_normal"):hc.index('for coh in ("LIDC", "Chaksu"):')], "hc", "exec"), H)
NB = 1000
proc = G["PROC"][coh]; files = glob.glob(f"{proc}/*.npz")
ALL = {os.path.basename(p): G["level_and_profile"](p) for p in files}
if coh == "Chaksu":
    TL, CAM = G["chaksu_true_levels"](files)
E = pickle.load(open(os.path.join(HERE, f"emb_dinov2_{coh}.pkl"), "rb"))
df = S.build_manifest(Path(proc)); assign = json.loads(Path(G["FOLDS"][coh]).read_text())["assignment"]
runs = G["load_runs"](coh); seeds = sorted(runs)
pct = lambda M: rankdata(M, axis=0) / len(M)
names = ["Field-disp", "DINOv2 ridge, train+val", "DINOv2 ridge, train only", "Field-disp + ridge", "Field-disp + another seed", "shuffled control + ridge"]
pt = {a: np.zeros(2) for a in names}; bt = {a: np.zeros((NB, 2)) for a in names}
rng = np.random.default_rng(7)
for k in range(5):
    sp = S.make_fold(df, assign, k, 5); c = runs[42][k]["H_fld"]; te = list(c["test_files"])
    D = np.asarray(c["test_d_profile"], float); P = D.shape[1]
    if coh == "LIDC":
        st = L["strata_ordinal"](np.stack([ALL[f][0] for f in te]), np.array([ALL[f][4] for f in te]))
    else:
        st = L["strata_binned"](np.stack([TL[f] for f in te]), np.array([CAM[f] for f in te]))
    ridge = {}
    for tag, pool in (("train+val", sp["train"] + sp["val"]), ("train only", sp["train"])):
        fit = [f for f in pool if f in E and ALL[f][3] >= 0]; assert not set(fit) & set(te)
        X = np.stack([E[f] for f in fit]); T = np.stack([E[f] for f in te]); mu, sd = X.mean(0), X.std(0) + 1e-9
        X = np.c_[(X - mu) / sd, np.ones(len(X))]; T = np.c_[(T - mu) / sd, np.ones(len(T))]
        Df = np.stack([ALL[f][1] for f in fit]); out = np.zeros_like(D); r0 = np.random.default_rng(0)
        for j in range(P):
            ok = np.isfinite(Df[:, j])
            w, _ = H["ridge_cv"](X[ok], H["rank_normal"](Df[ok, j], Df[ok, j]), r0, lams=10.0 ** np.arange(0, 7))
            out[:, j] = T @ w
        ridge[tag] = out
    F = {s: fields(runs[s][k]["H_fld"], "test", P) for s in seeds}; Z = {s: fields(runs[s][k]["H_fldp"], "test", P) for s in seeds}
    q = pct(ridge["train only"])
    pred = {names[0]: [F[s] for s in seeds], names[1]: [ridge["train+val"]], names[2]: [ridge["train only"]],
            names[3]: [pct(F[s]) + q for s in seeds],
            names[4]: [pct(F[s]) + pct(F[seeds[(i + 1) % 3]]) for i, s in enumerate(seeds)],
            names[5]: [pct(Z[s]) + q for s in seeds]}
    r = crank(D); rb = strat_mean(r, st)
    C = np.stack([np.bincount(b, minlength=len(r)) for b in boots_for(np.asarray(c["test_clusters"]), rng, NB)]).astype(float)
    for a in names:
        for p in pred[a]:
            w = 1 / (5 * len(pred[a])); s = crank(p)
            pt[a] += np.array(parts(s, r, rb)) * w; bt[a] += parts_boot(s, r, rb, C) * w
print(f"=== {coh}")
for a in names:
    print(f"  {a:26s} rho {pt[a].sum():+.3f} {ci(bt[a].sum(1))}  within level {pt[a][1]:+.3f} {ci(bt[a][:, 1])}")
for a, b in ((0, 1), (0, 2), (3, 0), (3, 2), (3, 4), (4, 0), (3, 5)):
    d, q = bt[names[a]] - bt[names[b]], pt[names[a]] - pt[names[b]]
    print(f"  {names[a]} minus {names[b]}: {q.sum():+.3f} {ci(d.sum(1))}; within {q[1]:+.3f} {ci(d[:, 1])}")
