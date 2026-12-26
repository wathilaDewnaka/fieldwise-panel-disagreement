"""What does a disagreement score measure? An exact split of a rank score by source.

A method that predicts how much readers disagree is usually scored by a Spearman
correlation, or by an AUC for "disputed" cases. On a bounded scale, readers can disagree
little about a case that they all rate near the end, so both scores can be high for a
method that only recognises the rating level. `source_split` says how much of the score
follows the level, how much follows the readers' systematic habits (when readers are
identified), and how much remains.

    st  = level_strata(readings.mean(1), n_readers=n)         # or bin_size=8 if continuous
    out = source_split(signal, readings.std(1), st)
    out["total"], out["level"], out["within"], out["level_only_max"]

With g the centred rank of the disagreement (Spearman) or the centred indicator of a
disputed case (AUC minus one half), s the centred ranks of the signal and g_bar the mean of
g among cases of equal level:
  1. level + within = total, exactly;
  2. `level` is the mean total over all permutations of the disagreement among cases of
     equal level, so `within` is zero on average for a signal that knows only the level, and
     exactly zero for a function of the level;
  3. no function of the level scores above `level_only_max`. A total below it is no
     evidence, by itself, that a method predicts which cases are disputed.
Pure numpy; one field at a time; nothing is trained.
"""
from __future__ import annotations

import numpy as np

from ._util import _avg_rank as _rank


def _centred_rank(x):
    r = _rank(np.asarray(x, float))
    return r - r.mean()


def level_strata(level, n_readers=None, groups=None, bin_size=None):
    """Stratum id per case. Ordinal ratings: equal mean, reader count and group. Continuous
    readings: `bin_size` cases adjacent in level within each group."""
    level = np.round(np.asarray(level, float), 6)
    n = len(level)
    keys = np.zeros(n, int) if groups is None else np.unique(groups, return_inverse=True)[1].ravel()
    if n_readers is not None:
        keys = np.unique(np.c_[keys, n_readers], axis=0, return_inverse=True)[1].ravel()
    if bin_size is None:
        return np.unique(np.c_[keys, level], axis=0, return_inverse=True)[1].ravel()
    out, nxt = np.zeros(n, int), 0
    for k in np.unique(keys):
        ix = np.flatnonzero(keys == k)
        ix = ix[np.argsort(level[ix], kind="stable")]
        m = max(1, len(ix) // bin_size)
        out[ix] = nxt + np.minimum(np.arange(len(ix)) // bin_size, m - 1)
        nxt += m
    return out


def _stratum_mean(g, strata):
    c = np.bincount(strata)
    return (np.bincount(strata, g) / np.maximum(c, 1))[strata]


def source_split(signal, disagreement, strata, habit_free=None, statistic="spearman"):
    """Split of Spearman's rho, or of AUC - 0.5 (`disagreement` then marks the disputed cases).

    `habit_free`: the disagreement after each reader's systematic deviation is subtracted
    (same kind as `disagreement`); adds "habit" and "remainder", which sum to "within".
    Returns floats; NaN if the signal or the disagreement is constant.
    """
    if statistic not in ("spearman", "auc"):
        raise ValueError(f"unknown statistic {statistic!r}")
    strata = np.unique(np.asarray(strata), return_inverse=True)[1].ravel()
    s = _centred_rank(signal)

    def centred(d):
        if statistic == "spearman":
            return _centred_rank(d)
        d = np.asarray(d, float)
        if not np.isin(d, (0, 1)).all():
            raise ValueError("statistic='auc' needs a 0/1 disagreement")
        return d - d.mean()

    g = centred(disagreement)
    gb = _stratum_mean(g, strata)
    if statistic == "spearman":
        den = np.sqrt((s ** 2).sum() * (g ** 2).sum())
        best = np.sqrt((gb ** 2).sum() / (g ** 2).sum()) if den > 0 else np.nan
    else:
        n1 = np.asarray(disagreement, float).sum()
        den = n1 * (len(g) - n1) if (s != 0).any() else 0.0
        best = (_centred_rank(gb) * g).sum() / den if den > 0 else np.nan
    part = lambda v: float((s * v).sum() / den) if den > 0 else float("nan")
    out = {"total": part(g), "level": part(gb), "within": part(g - gb), "level_only_max": float(best),
           "level_ceiling": float((gb ** 2).sum() / (g ** 2).sum()) if den > 0 else float("nan")}
    if habit_free is not None:
        a = centred(habit_free)
        out["remainder"] = part(a - _stratum_mean(a, strata))
        out["habit"] = out["within"] - out["remainder"]
    return out
