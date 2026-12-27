"""Does correcting the target for its mean remove the level from a disagreement score?

Mestdagh et al. (Psychol. Methods 23 (2018) 690-707) divide a standard deviation by the
largest one that is possible at the observed mean on a bounded scale. This script uses that
relative SD as the per-field target in place of the SD and re-scores the stored test
predictions. Nothing is trained or fitted.

PROTOCOL, fixed before the first run and reported whatever it shows. Post hoc.
Index    relative SD = SD / SD_max(mean, R). SD_max for R readings on [lo, hi] with a given
         mean has as many readings as possible at hi, the rest at lo and at most one between
         (exact for integer ratings). It is undefined (0/0) when the mean is lo or hi: those
         case-field pairs are left out; as a check they are kept with the value 0 instead.
Scope    the bounded fields: the seven ratings (1-5) on LIDC-IDRI and LNDb, the three
         cup-to-disc ratios (0-1) on Chaksu. The Chaksu size fields have no upper end.
Reported (a) share of pairs with an undefined index, and of defined pairs at its maximum of 1
         because the mean leaves only one possible set of ratings;
         (b) the level-only bound eta of the paper for the SD and for the index on the same
         pairs, also corrected for the number of strata (as in level_bound.py);
         (c) every arm's per-field rho against the index, split by level as in the paper, and
         Field-disp minus each arm. 95% intervals: fold-stratified, patient-clustered
         bootstrap, 1000 draws, ranks and strata held fixed.

    python mean_corrected.py LIDC | Chaksu | LNDb
"""
import sys, os
HERE = os.path.dirname(os.path.abspath(__file__)); coh = sys.argv[1]
src = open(os.path.join(HERE, "level_split.py"), encoding="utf8").read()
L = {"__file__": os.path.join(HERE, "level_split.py"), "__name__": "__main__"}
code = src.replace("PARTS = sys.argv[1:] or", "PARTS = [sys.argv[1]] or")
code = code.replace("def run(name, folds):", "def run(name, folds):\n    GOT.append((name, folds)); return\n\n\ndef _unused(name, folds):")
# keep the panel means and reader counts that level_split.py builds its strata from
code = code.replace('if __name__ == "__main__":', """
_so, _sb = strata_ordinal, strata_binned
def strata_ordinal(L, n):
    st = _so(L, n); SEEN[id(st)] = (st, L, n); return st
def strata_binned(L, cam):
    st = _sb(L, cam); SEEN[id(st)] = (st, L, None); return st


if __name__ == "__main__":""", 1)
L["GOT"], L["SEEN"] = [], {}
exec(compile(code, "ls", "exec"), L)
import numpy as np
from itertools import combinations_with_replacement
boots_for, ci, rankdata = L["boots_for"], L["ci"], L["rankdata"]
NB = 1000


def sd_max(mean, n, lo, hi):
    """Largest population SD of n readings on [lo, hi] with the given mean."""
    u = np.clip((np.asarray(mean, float) - lo) / (hi - lo), 0, 1) * n          # sum on the 0-1 scale
    u = np.where(np.abs(u - np.round(u)) < 1e-6, np.round(u), u)
    k = np.floor(u); rest = u - k
    return (hi - lo) * np.sqrt(np.maximum((k + rest ** 2) / n - (u / n) ** 2, 0))


def one_pattern(n, lo=1, hi=5):
    """Means (as sums) that only one multiset of n integer ratings can give."""
    c = {}
    for v in combinations_with_replacement(range(lo, hi + 1), n):
        c[sum(v)] = c.get(sum(v), 0) + 1
    return {s for s, m in c.items() if m == 1}


# exactness of sd_max on integer ratings, against enumeration
for n in (2, 3, 4):
    best = {}
    for v in combinations_with_replacement(range(1, 6), n):
        best[sum(v)] = max(best.get(sum(v), 0), np.std(v))
    assert all(abs(best[s] - sd_max(s / n, n, 1, 5)) < 1e-9 for s in best)


def split1(s, r, st):
    """level and within part of Spearman's rho on one field; NaN for a constant column."""
    s = rankdata(s); s = s - s.mean(); den = np.sqrt((s ** 2).sum() * (r ** 2).sum())
    rb = (np.bincount(st, r) / np.maximum(np.bincount(st), 1))[st]
    return s, rb, (((s * rb).sum() / den, (s * (r - rb)).sum() / den) if den > 0 else (np.nan, np.nan))


def boot1(s, r, rb, C):
    n = C.sum(1); S1, R1, B1 = C @ s, C @ r, C @ rb
    den = np.sqrt(np.maximum((C @ s ** 2 - S1 ** 2 / n) * (C @ r ** 2 - R1 ** 2 / n), 0))
    with np.errstate(all="ignore"):
        lv = np.where(den > 1e-9, (C @ (s * rb) - S1 * B1 / n) / den, np.nan)
        tot = np.where(den > 1e-9, (C @ (s * r) - S1 * R1 / n) / den, np.nan)
    return np.c_[lv, tot - lv]


def score(name, folds, keep_undefined):
    rng = np.random.default_rng(5); arms = [a for a in L["ARMS"] if all(a in f["preds"] for f in folds)]
    eta = {"sd": [], "index": []}; etac = {"sd": [], "index": []}
    pt = {a: np.zeros(2) for a in arms}; bt = {a: np.zeros((NB, 2)) for a in arms}
    und = tot = top = forced = 0
    for f in folds:
        _, M, R = L["SEEN"][id(f["st"])]; D = f["D"]; n = len(D)
        ordinal = R is not None; P = D.shape[1] if ordinal else 3
        lo, hi, R = (1, 5, R) if ordinal else (0, 1, np.full(n, 5))
        C = np.stack([np.bincount(b, minlength=n) for b in boots_for(f["cl"], rng, NB)]).astype(float)
        fpt = {a: [] for a in arms}; fbt = {a: [] for a in arms}
        for j in range(P):
            mx = sd_max(M[:, j], R, lo, hi); ok = mx > 1e-9
            idx = np.where(ok, D[:, j] / np.where(ok, mx, 1), 0.0)
            idx = np.round(idx / idx.max(), 6)                  # equal readings must tie exactly
            und += (~ok).sum(); tot += n
            if ordinal:
                one = np.array([round(m * q) in one_pattern(q) for m, q in zip(M[:, j], R)])
                forced += (one & ok).sum(); top += np.isclose(idx[ok], idx[one & ok].max() if (one & ok).any() else np.inf).sum()
            use = np.ones(n, bool) if keep_undefined else ok
            st = np.unique(f["st"][use, j], return_inverse=True)[1]; k, m = st.max() + 1, use.sum()
            for t, y in (("sd", D[use, j]), ("index", idx[use])):
                r = rankdata(y); r = r - r.mean(); rb = (np.bincount(st, r) / np.bincount(st))[st]
                e2 = (rb ** 2).sum() / (r ** 2).sum()
                eta[t].append(np.sqrt(e2)); etac[t].append(np.sqrt(max(0, 1 - (1 - e2) * (m - 1) / (m - k))))
            for a in arms:
                q, b = [], []
                for p in f["preds"][a]:
                    s, rb, v = split1(np.asarray(p, float)[use, j], r, st)
                    q.append(v); b.append(boot1(s, r, rb, C[:, use]))
                fpt[a].append(q); fbt[a].append(b)
        for a in arms:                                       # fields, then networks, then folds
            pt[a] += np.nan_to_num(np.nanmean(np.array(fpt[a]), 0)).mean(0) / len(folds)
            bt[a] += np.nan_to_num(np.nanmean(np.array(fbt[a]), 0)).mean(0) / len(folds)
    print(f"\n=== {name}; undefined pairs {'kept as 0' if keep_undefined else 'left out'}: {100 * und / tot:.1f}% of {tot} undefined"
          + (f"; of the defined, {100 * forced / (tot - und):.1f}% have a mean that only one set of ratings gives (index 1), {100 * top / (tot - und):.1f}% are at 1" if forced else ""))
    for t in ("sd", "index"):
        print(f"  level-only bound for the {t:5s}: {np.mean(eta[t]):.3f} (corrected {np.mean(etac[t]):.3f})")
    for a in arms:
        l, w = pt[a]; d = bt["H_fld"] - bt[a]; q = pt["H_fld"] - pt[a]; B = bt[a]
        print(f"  {a:7s} rho {l + w:+.3f} {ci(B.sum(1))} = level {l:+.3f} {ci(B[:, 0])} + within {w:+.3f} {ci(B[:, 1])}" +
              ("" if a == "H_fld" else f"   Field-disp minus it: {q.sum():+.3f} {ci(d.sum(1))}; within {q[1]:+.3f} {ci(d[:, 1])}"), flush=True)


for name, folds in L["GOT"]:
    if name in ("LIDC", "Chaksu", "LNDb"):
        for keep in (False, True) if name != "Chaksu" else (False,):
            score(name + (" (three ratios)" if name == "Chaksu" else ""), folds, keep)
