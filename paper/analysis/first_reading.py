"""Does the image signal add to what the first reader's own rating already tells?

Scores recorded readings and stored predictions. No network or image model is trained.

PROTOCOL, fixed before the first run and reported whatever it shows. Post hoc.
Setting  one reader has reported (the first reading); a second reader can re-read 10% of the
         field entries. Items, readings and the definition of a substantially different second
         reading ("changed") are those of second_reading.py. Entries are (item, field, first
         reader); every other reader serves as the second with equal weight.
Rules    image       within-fold percentile of the method's field signal (no reading used)
         first       share of changed second readings among entries of the other four folds with
                     the same field and the same first rating (LIDC-IDRI) or the same tenth of the
                     camera-normalised first reading (Chaksu); a table, no image
         both        mean of the within-fold percentiles of the two (no weight is fitted)
         random      any 10%
Measure  changed second readings per 100 re-reads (primary); share of the first-reading error
         removed (secondary, as in second_reading.py).
Split    the image rule's yield is written exactly as base rate + the part expected from the
         first ratings of the flagged entries (stratum means within the fold) + the rest.
Claim    the image adds to the first reading if both - first is above zero.
Second   version, added after the first run, in which "both" was BELOW "first" on both cohorts
version  (LIDC-IDRI 40.2 against 45.6, Chaksu 36.7 against 40.1), so the claim failed for the mean
         of percentiles. Entries with the same first rating still changed more often when the image
         signal flagged them, so two rules that use the image inside a first rating were added:
         tie         the first rule, with ties broken by the image signal (nothing is fitted)
         table2      the first rule's table split further by fifths of the image signal's
                     within-fold percentile, from the other four folds
         On LIDC-IDRI table2 gained +6.2 over "first" (45.6 to 51.8), so LIDC-IDRI is the pilot
         for it. Chaksu had not been scored with table2 or tie at that point. Written before that
         run: Chaksu is the confirmation, run once and reported whatever it shows. The claim is
         table2 - first above zero for Field-disp. Controls, also added before it: the same table
         with the shuffled-panel network and with single-signal arms (confidence, DUP, Soft-KL),
         which must gain less than Field-disp if the panel's field-level information matters.
Interval fold-stratified, patient-clustered bootstrap, 1000 draws, flags re-selected in every
         draw from fixed percentiles, seeds pooled draw by draw.

    python first_reading.py LIDC ; python first_reading.py Chaksu
"""
import sys, os
HERE = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(HERE, "second_reading.py"), encoding="utf8").read()
Q = {"__file__": os.path.join(HERE, "second_reading.py"), "__name__": "sr"}
exec(compile(src[:src.index("CH, E0, GA = {}")], "sr", "exec"), Q)
import numpy as np
from scipy.stats import rankdata
coh, runs, folds, Y, thr, P, NR, R, use = (Q[k] for k in ("coh", "runs", "folds", "Y", "thr", "P", "NR", "R", "use"))
SEEDS, BUD, NB = (42, 43, 44), .10, 1000
ARMS = ("H_fld", "P_emd", "H_disp", "H_fldp", "B_kl", "D_reg", "A_cls")
PER_FIELD = ("H_fld", "P_emd", "H_disp", "H_fldp")
def signal(r, a):
    if a in PER_FIELD:
        return np.asarray(r[a]["test_panel_disp_fields"], float)
    return np.repeat(np.asarray(r[a][f"test_{R.ships(a)}"], float)[:, None], P, 1)
rel = np.array([coh != "LIDC" and j >= NR for j in range(P)])          # size fields: relative differences
data = []
for k in folds:
    c = runs[42][k]["H_fld"]; files = list(c["test_files"]); nr = 4 if coh == "LIDC" else 5
    keep = np.array([use[f] and Y[f].shape[0] == nr and np.isfinite(Y[f]).all() for f in files])
    V = np.stack([Y[f] for f, u in zip(files, keep) if u])                   # items, readers, fields
    a, b = V[:, :, None], V[:, None]; d = np.abs(a - b); d = np.where(rel, d / ((a + b) / 2), d)
    off = ~np.eye(nr, dtype=bool); ch = (d >= thr - 1e-12)[:, off].reshape(len(V), nr, nr - 1, P).mean(2)
    tot = V.sum(1)[:, None, None]; rest = (tot - a - b) / (nr - 2); sc = np.where(rel, V.mean(1), 1.0)[:, None, None]
    e0 = np.abs(a - rest) / sc; ga = (e0 - np.abs((a + b) / 2 - rest) / sc)[:, off].reshape(len(V), nr, nr - 1, P).mean(2)
    er = e0[:, off].reshape(len(V), nr, nr - 1, P).mean(2)
    data.append(dict(k=k, keep=keep, V=V, ch=ch, ga=ga, er=er, cl=np.asarray(c["test_clusters"])[keep], fs=[f for f, u in zip(files, keep) if u]))
if coh == "Chaksu":
    cam = [np.array([str(np.load(Q["proc"] / f, allow_pickle=True)["camera"]) if "camera" in np.load(Q["proc"] / f, allow_pickle=True).files else "?" for f in x["fs"]]) for x in data]
    if cam[0][0] == "?":
        cam = [np.array([f.split("_")[0] for f in x["fs"]]) for x in data]
    print("cameras:", {c: int(sum((m == c).sum() for m in cam)) for c in np.unique(np.concatenate(cam))})
    allV, allc = np.concatenate([x["V"] for x in data]), np.concatenate(cam)
    med = {c: np.median(allV[allc == c].reshape(-1, P), 0) for c in np.unique(allc)}
    nv = [np.stack([v / np.where(rel, med[c], 1) for v, c in zip(x["V"], m)]) for x, m in zip(data, cam)]
    edges = np.quantile(np.concatenate(nv).reshape(-1, P), np.arange(.1, .95, .1), axis=0)
    key = [np.stack([np.searchsorted(edges[:, j], x[..., j], side="right") for j in range(P)], -1) for x in nv]
else:
    key = [x["V"].astype(int) for x in data]
fm = np.concatenate([x["er"] for x in data]).mean((0, 1))
K = max(x.max() for x in key) + 1
def table(ks, vals):
    s, n = np.zeros((P, K)), np.zeros((P, K))
    for q, v in zip(ks, vals):
        for j in range(P):
            s[j] += np.bincount(q[..., j].ravel(), v[..., j].ravel(), K); n[j] += np.bincount(q[..., j].ravel(), minlength=K)
    return s / np.maximum(n, 1)
pct = lambda x: np.stack([(rankdata(x[..., j]) - .5).reshape(x.shape[:-1]) / x[..., j].size for j in range(P)], -1)
rng = np.random.default_rng(0); names = ["first", "random"] + [f"{r}:{a}" for a in ARMS for r in ("image", "both", "tie", "table2")]
pt = {n: np.zeros(4) for n in names}; bt = {n: np.zeros((NB, 4)) for n in names}
for i, x in enumerate(data):
    n, nr = x["ch"].shape[:2]; o = [j for j in range(5) if j != i]
    T = table([key[j] for j in o], [data[j]["ch"] for j in o]); first = np.stack([T[j][key[i][..., j]] for j in range(P)], -1)
    U = table([key[i]], [x["ch"]]); exp = np.stack([U[j][key[i][..., j]] for j in range(P)], -1)
    g, e = (x["ga"] / fm).ravel(), (x["er"] / fm).ravel(); c, ex = x["ch"].ravel(), exp.ravel(); item = np.repeat(np.arange(n), nr * P)
    grp = [np.flatnonzero(x["cl"] == u) for u in np.unique(x["cl"])]
    B = np.stack([np.bincount(np.concatenate([grp[t] for t in rng.integers(0, len(grp), len(grp))]), minlength=n) for _ in range(NB)]).astype(np.float32)
    B = np.concatenate([np.ones((1, n), np.float32), B])
    jit = rng.random(first.size) * 1e-7
    base = (B[:, item] @ c) / B[:, item].sum(1); etot = B[:, item] @ e
    BI = B[:, item]; btot = BI.sum(1, keepdims=True)
    def score(q):
        od = np.argsort(-(q.ravel() + jit))[:int(.3 * q.size)]; w = BI[:, od]; cum = np.cumsum(w, 1); lim = BUD * btot
        assert (cum[:, -1:] >= lim).all()                                  # the first 30% always cover the 10% budget
        f = np.clip(lim - (cum - w), 0, w); m = f.sum(1)
        y, z = (f @ c[od]) / m, (f @ ex[od]) / m
        return np.stack([100 * y, 100 * (z - base), 100 * (y - z), 100 * (f @ g[od]) / etot], 1)
    def add(name, v, w):
        pt[name] += v[0] * w; bt[name] += v[1:] * w
    pf = pct(first); add("first", score(pf), 1 / 5)
    add("random", np.stack([100 * base, 0 * base, 0 * base, 100 * BUD * (B[:, item] @ g) / etot], 1), 1 / 5)
    for a in ARMS:
        for s in SEEDS:
            z = pct(np.repeat(signal(runs[s][x["k"]], a)[x["keep"]][:, None], nr, 1))
            add(f"image:{a}", score(z), 1 / 15); add(f"both:{a}", score((z + pf) / 2), 1 / 15); add(f"tie:{a}", score(pf + 1e-5 * z), 1 / 15)
            fifth = {j: np.minimum((pct(np.repeat(signal(runs[s][data[j]["k"]], a)[data[j]["keep"]][:, None], nr, 1)) * 5).astype(int), 4) for j in range(5)}
            num = den = 0
            for j in o:
                t, m = np.zeros((P, K * 5)), np.zeros((P, K * 5)); q = key[j] * 5 + fifth[j]
                for f in range(P):
                    t[f] = np.bincount(q[..., f].ravel(), data[j]["ch"][..., f].ravel(), K * 5); m[f] = np.bincount(q[..., f].ravel(), minlength=K * 5)
                num, den = num + t, den + m
            T2 = num / np.maximum(den, 1); q = key[i] * 5 + fifth[i]
            add(f"table2:{a}", score(pct(np.stack([T2[f][q[..., f]] for f in range(P)], -1)) + 1e-5 * z), 1 / 15)
ci = lambda v: f"[{np.percentile(v, 2.5):+.1f}, {np.percentile(v, 97.5):+.1f}]"
print(f"=== {coh}: {sum(len(x['V']) for x in data)} items, {sum(x['ch'].size for x in data)} entries. Changed per 100 re-reads = base + first rating + rest | % of first-reading error removed")
for m in names:
    p = pt[m]; print(f"  {m:14s} {p[0]:5.1f} {ci(bt[m][:, 0])} = {pt['random'][0]:.1f} {p[1]:+5.1f} {ci(bt[m][:, 1])} {p[2]:+5.1f} {ci(bt[m][:, 2])} | {p[3]:.2f}")
for u, v in (("tie:H_fld", "first"), ("table2:H_fld", "first"), ("table2:H_fld", "table2:P_emd"), ("tie:H_fld", "tie:P_emd"), ("table2:H_disp", "table2:H_fld"), ("table2:H_disp", "first"), ("table2:P_emd", "first"), ("table2:H_fldp", "first"), ("table2:H_fld", "table2:H_fldp"), ("table2:H_fld", "table2:B_kl"), ("table2:H_fld", "table2:D_reg"), ("table2:H_fld", "table2:A_cls"), ("both:H_fld", "first"), ("both:H_fld", "image:H_fld"), ("image:H_fld", "first"), ("both:H_fld", "both:P_emd"), ("both:P_emd", "first"), ("both:H_disp", "first"), ("both:H_disp", "both:H_fld")):
    q = bt[u] - bt[v]; print(f"  {u} - {v}: changed {pt[u][0] - pt[v][0]:+.1f} {ci(q[:, 0])}; error {pt[u][3] - pt[v][3]:+.2f} [{np.percentile(q[:, 3], 2.5):+.2f}, {np.percentile(q[:, 3], 97.5):+.2f}]")
