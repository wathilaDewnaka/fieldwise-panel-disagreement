"""External check of first_reading.py's combined rule: LIDC-IDRI tables applied unchanged to LNDb.

Scores recorded readings and stored predictions. No network or image model is trained.

PROTOCOL, written before the first run; run once and reported whatever it shows. Post hoc.
Why      The combined rule (first rating x fifth of the image signal) was designed after the first
         LIDC-IDRI result and gained there (+6.2 changed readings per 100); on Chaksu it was not
         confirmed (+0.7, 95% interval -0.5 to 1.5). LNDb had not been looked at with any
         first-reading rule. Its readings are blinded and it took no part in any choice.
Items    the 177 labelled LNDb nodules of the paper's external test (2-3 readers). An entry is
         (nodule, field, first reader); the other readers serve as the second with equal weight.
         "Changed" = the second differs from the first by at least 2 rating points.
Rules    first       the share of changed second readings per field and first rating, counted on
                     the LIDC-IDRI four-reader test nodules
         combined    the same share per field, first rating and fifth of the image signal, counted
                     on LIDC-IDRI with each arm's own test predictions (all folds and seeds);
                     ties are broken by the image signal
         image, random   as in first_reading.py
         On LNDb the signal of each of the 15 networks is turned into percentiles over the 177
         nodules. Nothing else is taken from LNDb.
Claim    combined - first above zero for Field-disp. Controls: the shuffled-panel network and the
         single-signal arms. Budget 10%; 95% patient-clustered bootstrap, 1000 draws, flags
         re-selected in every draw, the 15 networks pooled draw by draw.

    python first_reading_lndb.py        (needs data/runs/*/external_lndb, which is not shared)
"""
import sys, os, glob
HERE = os.path.dirname(os.path.abspath(__file__)); sys.argv = [sys.argv[0], "LIDC"]
src = open(os.path.join(HERE, "first_reading.py"), encoding="utf8").read()
Q = {"__file__": os.path.join(HERE, "first_reading.py"), "__name__": "fr"}
exec(compile(src[:src.index("rng = np.random.default_rng(0)")], "fr", "exec"), Q)
ls = open(os.path.join(HERE, "level_split.py"), encoding="utf8").read()
G = {"__file__": os.path.join(HERE, "level_split.py"), "__name__": "ls"}
exec(compile(ls, "ls", "exec"), G)
import numpy as np
from pathlib import Path
data, key, runs, signal, pct, table, ARMS, SEEDS, P = (Q[k] for k in ("data", "key", "runs", "signal", "pct", "table", "ARMS", "SEEDS", "P"))
BUD, NB, K = .10, 1000, 6
fifth = lambda z: np.minimum((z * 5).astype(int), 4)

# LIDC-IDRI tables
T1 = np.zeros((P, K)); t = table(key, [x["ch"] for x in data]); T1[:, :t.shape[1]] = t
T2 = {}
for a in ARMS:
    num, den = np.zeros((P, K * 5)), np.zeros((P, K * 5))
    for s in SEEDS:
        for x, q in zip(data, key):
            z = np.repeat(signal(runs[s][x["k"]], a)[x["keep"]][:, None], q.shape[1], 1); c = q * 5 + fifth(pct(z))
            for f in range(P):
                num[f] += np.bincount(c[..., f].ravel(), x["ch"][..., f].ravel(), K * 5); den[f] += np.bincount(c[..., f].ravel(), minlength=K * 5)
    T2[a] = np.where(den > 0, num / np.maximum(den, 1), np.repeat(T1, 5, 1))

# LNDb readings: each field's histogram times the number of readers gives its ratings
os.chdir(G["ROOT"]); M = {}
for d in [G["W"]["LIDC"]] + [G["DIRS"]["LIDC"][s] for s in SEEDS]:
    for a, v in G["EXT"].load(Path(d) / "external_lndb").items():
        for k, r in v.items():
            M.setdefault(a, {}).setdefault(k, r)
lab = [v for v in (G["G"]["level_and_profile"](p) for p in glob.glob(f"{G['PROC']['LNDb']}/*.npz")) if v[3] >= 0]
r0 = next(iter(M["H_fld"].values())); D = np.asarray(r0["test_d_profile"], float); cl = np.asarray(r0["test_clusters"])
used, nod = set(), []
for i in range(len(D)):
    j = next(j for j, v in enumerate(lab) if j not in used and v[2] == cl[i] and np.allclose(v[1], D[i], equal_nan=True)); used.add(j); nod.append(lab[j])
it, fd, r1, ch = [], [], [], []
for i, v in enumerate(nod):
    c = v[5] * v[4]; assert np.allclose(c, np.round(c), atol=1e-3)
    for f in range(P):
        y = np.repeat(np.arange(1, 6), np.round(c[f]).astype(int))
        for u in range(len(y)):
            o = np.delete(y, u); it.append(i); fd.append(f); r1.append(y[u]); ch.append(np.mean(np.abs(o - y[u]) >= 2))
it, fd, r1, ch = map(np.asarray, (it, fd, r1, ch))
print(f"LNDb: {len(D)} nodules, {len(ch)} entries; networks per arm {[len(M[a]) for a in ARMS]}")
rng = np.random.default_rng(0); grp = [np.flatnonzero(cl == u) for u in np.unique(cl)]
B = np.concatenate([np.ones((1, len(D))), np.stack([np.bincount(np.concatenate([grp[t] for t in rng.integers(0, len(grp), len(grp))]), minlength=len(D)) for _ in range(NB)])])[:, it]
jit = rng.random(len(ch)) * 1e-7


def rank(q):                                                       # percentile over the entries of a field
    out = np.zeros(len(q))
    for f in range(P):
        m = fd == f; out[m] = (Q["rankdata"](q[m]) - .5) / m.sum()
    return out


def score(q):
    od = np.argsort(-(q + jit)); w = B[:, od]; cum = np.cumsum(w, 1); f = np.clip(BUD * cum[:, -1:] - (cum - w), 0, w)
    return 100 * (f @ ch[od]) / f.sum(1)


out = {"first": score(rank(T1[fd, r1])), "random": 100 * (B @ ch) / B.sum(1)}
for a in ARMS:
    im, co = 0, 0
    for r in M[a].values():
        z = pct(G["fields"](r, "test", P))[it, fd]
        im = im + score(rank(z)) / len(M[a]); co = co + score(rank(T2[a][fd, r1 * 5 + fifth(z)]) + 1e-5 * z) / len(M[a])
    out[f"image:{a}"], out[f"combined:{a}"] = im, co
ci = lambda v: f"[{np.percentile(v, 2.5):+.1f}, {np.percentile(v, 97.5):+.1f}]"
for m, v in out.items():
    print(f"  {m:16s} {v[0]:5.1f} {ci(v[1:])}")
for u, v in [(f"combined:{a}", "first") for a in ARMS] + [("combined:H_fld", f"combined:{a}") for a in ARMS[1:]] + [("image:H_fld", "random"), ("image:H_fld", "first")]:
    print(f"  {u} - {v}: {out[u][0] - out[v][0]:+.1f} {ci(out[u][1:] - out[v][1:])}")
