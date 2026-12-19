"""Second-reading replay and pair-to-pair agreement on recorded readings (no retraining).

PROTOCOL, written 2026-12-19 before the Chaksu run (LIDC-IDRI = pilot, Chaksu = confirmation,
run once, reported whatever it shows). Post hoc: added after the main results.

Items    LIDC-IDRI nodules with exactly four readers; Chaksu images; a case-field pair needs
         >= 4 recorded values. Test predictions of the 15 stored networks (3 seeds x 5 folds).
Flagging as in the field-prioritisation analysis: within-fold percentile of each field's signal,
         the 10% highest case-field pairs are re-read.
Replay   every ordered (first, second) reader pair is played, with equal weight.
Primary  'changed': second reading differs substantially from the first, per 100 re-reads.
         LIDC-IDRI: by >= 2 rating points. Chaksu (continuous): the absolute difference
         (divided by the two readings' mean for size fields) is in the top 20% of that field's
         reader-pair differences over the cohort.
Second.  'closer': reduction in |report - mean of the remaining readers| when the first value is
         replaced by the mean of first and second, as % of the cohort's total first-reading
         error, each field's errors divided by the field's mean first-reading error.
Contrast Field-disp minus Field-soft; 95% fold-stratified patient-clustered bootstrap, 1000
         draws, flags re-selected in every draw, seeds pooled draw by draw.
Pairs    per-field Spearman between the |difference| of one reader pair and that of a disjoint
         pair (mean over disjoint pairs), and between Field-disp / Field-soft and one pair.

    python second_reading.py LIDC ; python second_reading.py Chaksu
"""
ROOT = __import__("pathlib").Path(__file__).resolve().parents[2].as_posix()
import sys, os, io, contextlib, pickle, itertools
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from pathlib import Path
from scipy.stats import rankdata
with contextlib.redirect_stdout(io.StringIO()):
    import ms_subsets_w as MS
R = MS.R
from backend.config import paths
HERE = Path(__file__).parent
coh = sys.argv[1]; SEEDS = (42, 43, 44); NB = 1000; BUD = 0.10
runs = {s: R.load_run(MS.COH[coh][s], s) for s in SEEDS}
folds = sorted(runs[42])
proc = Path(ROOT) / MS.PROC[coh]

def readings():
    out = {}
    files = [f for k in folds for f in runs[42][k]["H_fld"]["test_files"]]
    if coh == "LIDC":
        from backend.domains.field_opinions import lidc_ratings
        for f in files:
            m = lidc_ratings(np.load(proc / f, allow_pickle=True)["annotation_ids"]).astype(float)
            out[f] = m
    else:
        from backend.domains.report_condition import CHAKSU_ATTRS, chaksu_fields
        T = chaksu_fields(Path(paths().chaksu_raw))
        for f in files:
            rows = list(T[str(np.load(proc / f, allow_pickle=True)["series_uid"])].values())
            m = np.full((len(rows), len(CHAKSU_ATTRS)), np.nan)
            for r, row in enumerate(rows):
                for j, a in enumerate(CHAKSU_ATTRS):
                    try: x = float(row.get(a, ""))
                    except ValueError: continue
                    if np.isfinite(x) and x > 0: m[r, j] = x
            out[f] = m
    return out

Y = readings()
NR = 3 if coh == "Chaksu" else 0            # first NR fields are ratios (absolute differences)
P = next(iter(Y.values())).shape[1]
def diff(a, b, j):
    d = abs(a - b)
    return d if coh == "LIDC" or j < NR else d / ((a + b) / 2)
# sanity: the readings reproduce the stored profile's order
H = runs[42][folds[0]]["H_fld"]; D0 = np.asarray(H["test_d_profile"], float)
chk = np.array([[np.nanstd(Y[f][:, j]) / (1 if coh == "LIDC" or j < NR else np.nanmean(Y[f][:, j]))
                 for j in range(P)] for f in H["test_files"]])
print("check: min per-field Spearman of recomputed vs stored d:",
      round(min(np.corrcoef(rankdata(chk[:, j]), rankdata(D0[:, j]))[0, 1] for j in range(P)), 4))
use = {f: (m.shape[0] == 4 if coh == "LIDC" else True) for f, m in Y.items()}
if coh == "LIDC": thr = np.full(P, 2.0)
else:
    thr = np.array([np.quantile([diff(a, b, j) for m in Y.values()
            for a, b in itertools.combinations(m[np.isfinite(m[:, j]), j], 2)], 0.8) for j in range(P)])
CH, E0, GA = {}, {}, {}
for f, m in Y.items():
    c = np.full(P, np.nan); e = c.copy(); g = c.copy()
    if use[f]:
        for j in range(P):
            v = m[np.isfinite(m[:, j]), j]
            if len(v) < 4: continue
            ch, er, ga = [], [], []
            sc = 1 if coh == "LIDC" or j < NR else v.mean()
            for a, b in itertools.permutations(range(len(v)), 2):
                rest = np.delete(v, [a, b]).mean()
                e0 = abs(v[a] - rest) / sc; e1 = abs((v[a] + v[b]) / 2 - rest) / sc
                ch.append(diff(v[a], v[b], j) >= thr[j]); er.append(e0); ga.append(e0 - e1)
            c[j], e[j], g[j] = np.mean(ch), np.mean(er), np.mean(ga)
    CH[f], E0[f], GA[f] = c, e, g
fm = np.nanmean(np.stack(list(E0.values())), 0)
print(f"{coh}: items {sum(use.values())}, threshold per field {np.round(thr, 3)}, field mean first-reading error {np.round(fm, 3)}")

def pct(x): return np.column_stack([(rankdata(x[:, j]) - .5) / len(x) for j in range(x.shape[1])])
rng = np.random.default_rng(0)
def sig(fr, n):
    f = lambda a: np.asarray(fr[a]["test_panel_disp_fields"], float)
    one = lambda a: np.repeat(np.asarray(fr[a][f"test_{R.ships(a)}"], float)[:, None], P, 1)
    S = {"H_fld": f("H_fld"), "H_disp": f("H_disp"), "P_emd": f("P_emd"),
         "D_reg": one("D_reg"), "A_cls": one("A_cls")}
    S["H_fld_mean"] = np.repeat(pct(f("H_fld")).mean(1)[:, None], P, 1)
    return S
def score(S, c, g, e, d, idx, jit):
    ok = np.isfinite(c[idx]); o = {}
    S = dict(S); S["true_case"] = np.repeat(d[:, None], P, 1)
    n = int(round(BUD * ok.sum())); tot = np.nansum(e[idx])
    for m, x in S.items():
        q = pct(x[idx]) + jit[idx]; q = np.where(ok, q, -1).ravel()
        top = np.argpartition(-q, n - 1)[:n]
        o[m] = (100 * c[idx].ravel()[top].mean(), 100 * g[idx].ravel()[top].sum() / tot)
    o["random"] = (100 * np.nanmean(c[idx]), 100 * BUD * np.nansum(g[idx]) / tot)
    return o
# folds run as separate processes: "<cohort> fold <k>" writes a part, "<cohort> merge" reads them
MODE = sys.argv[2] if len(sys.argv) > 2 else "all"
part = lambda k: HERE / f"second_reading_{coh}_part{k}.pkl"
rows = {s: [] for s in SEEDS}
for k in (folds if MODE == "all" else [int(sys.argv[3])] if MODE == "fold" else []):
    files = list(runs[42][k]["H_fld"]["test_files"]); keep = np.array([use[f] for f in files])
    fs = [f for f in files if use[f]]
    c = np.stack([CH[f] for f in fs]); g = np.stack([GA[f] for f in fs]) / fm; e = np.stack([E0[f] for f in fs]) / fm
    d = np.asarray(runs[42][k]["H_fld"]["test_disagreement"], float)[keep]
    cl = np.asarray(runs[42][k]["H_fld"]["test_clusters"])[keep]
    grp = [np.flatnonzero(cl == u) for u in np.unique(cl)]
    r = np.random.default_rng(7000 + k)
    B = [np.concatenate([grp[i] for i in r.integers(0, len(grp), len(grp))]) for _ in range(NB)]
    jit = np.random.default_rng(k).random(c.shape) * 1e-9
    for s in SEEDS:
        assert list(runs[s][k]["H_fld"]["test_files"]) == files
        S = {m: x[keep] for m, x in sig(runs[s][k], len(files)).items()}
        rows[s].append((score(S, c, g, e, d, np.arange(len(fs)), jit), [score(S, c, g, e, d, b, jit) for b in B]))
    print("fold", k, "done", flush=True)
if MODE == "fold":
    pickle.dump(rows, open(part(int(sys.argv[3])), "wb")); sys.exit()
if MODE == "merge":
    for k in folds:
        x = pickle.load(open(part(k), "rb")); [rows[s].extend(x[s]) for s in SEEDS]; part(k).unlink()
M = list(rows[42][0][0])
pt = {m: np.mean([[r[0][m] for r in rows[s]] for s in SEEDS], (0, 1)) for m in M}
dr = {m: np.mean([[[x[m] for x in r[1]] for r in rows[s]] for s in SEEDS], (0, 1)) for m in M}
print("per 100 re-reads: changed | % of first-reading error removed")
for m in M: print(f"  {m:11s} {pt[m][0]:5.1f}  {pt[m][1]:5.2f}")
for m in M[1:]:
    q = np.percentile(dr["H_fld"] - dr[m], [2.5, 97.5], 0); dd = pt["H_fld"] - pt[m]
    print(f"  H_fld-{m:11s} {dd[0]:+5.1f} [{q[0,0]:+5.1f},{q[1,0]:+5.1f}]   {dd[1]:+5.2f} [{q[0,1]:+5.2f},{q[1,1]:+5.2f}]")
# pair-to-pair
def rho(a, b):
    ok = np.isfinite(a) & np.isfinite(b)
    return np.corrcoef(rankdata(a[ok]), rankdata(b[ok]))[0, 1]
nr = 4 if coh == "LIDC" else 5; pairs = list(itertools.combinations(range(nr), 2)); acc = {"pair": [], "H_fld": [], "P_emd": []}
for k in folds:
    files = list(runs[42][k]["H_fld"]["test_files"]); keep = np.array([use[f] and len(Y[f]) == nr for f in files])
    A = np.stack([Y[f] for f, q in zip(files, keep) if q])
    for j in range(P):
        dd = {p: np.array([diff(x[p[0], j], x[p[1], j], j) for x in A]) for p in pairs}
        acc["pair"].append(np.mean([rho(dd[p], dd[q]) for p, q in itertools.combinations(pairs, 2) if not set(p) & set(q)]))
        for m in ("H_fld", "P_emd"):
            acc[m].append(np.mean([rho(np.asarray(runs[s][k][m]["test_panel_disp_fields"], float)[keep, j], dd[p]) for s in SEEDS for p in pairs]))
print("Spearman with one reader pair's disagreement:", {m: round(float(np.mean(v)), 3) for m, v in acc.items()})
pickle.dump({"pt": pt, "dr": dr, "pairs": acc, "thr": thr}, open(HERE / f"second_reading_{coh}.pkl", "wb"))
