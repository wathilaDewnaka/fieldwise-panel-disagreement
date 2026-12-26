"""The level split of Spearman's rho (paper/analysis/level_split.py) on synthetic data."""
import ast
from pathlib import Path

import numpy as np
from scipy.stats import rankdata, spearmanr

SRC = Path(__file__).resolve().parents[2] / "paper" / "analysis" / "level_split.py"


def _functions():
    """The pure functions only: importing the script would look for the datasets."""
    tree = ast.parse(SRC.read_text(encoding="utf8"))
    keep = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name != "run"]
    ns = {"np": np, "rankdata": rankdata, "BIN": 8}
    exec(compile(ast.Module(keep, []), str(SRC), "exec"), ns)
    return ns


F = _functions()


def _data(seed=0, n=240, p=3):
    rng = np.random.default_rng(seed)
    ratings = rng.integers(1, 6, (n, 4, p)).astype(float)
    L, D = ratings.mean(1), ratings.std(1)
    return rng, L, D, F["strata_ordinal"](L, np.full(n, 4))


def test_parts_add_up_to_spearman():
    rng, L, D, st = _data()
    x = rng.normal(size=D.shape) + D
    r = F["crank"](D)
    lv, wi = F["parts"](F["crank"](x), r, F["strat_mean"](r, st))
    assert np.isclose(lv + wi, np.mean([spearmanr(x[:, j], D[:, j])[0] for j in range(D.shape[1])]))


def test_a_function_of_the_level_scores_zero_within():
    _, L, D, st = _data()
    r = F["crank"](D)
    lv, wi = F["parts"](F["crank"]((L - 1) * (5 - L)), r, F["strat_mean"](r, st))
    assert abs(wi) < 1e-12 and lv > 0.3


def test_level_part_is_the_mean_over_within_level_shuffles():
    rng, L, D, st = _data()
    s, r = F["crank"](rng.normal(size=D.shape) + D), F["crank"](D)
    rb = F["strat_mean"](r, st)
    den = np.sqrt((s ** 2).sum(0) * (r ** 2).sum(0))
    sh = [((s * F["permuted"](r, st, rng)).sum(0) / den).mean() for _ in range(3000)]
    assert abs(np.mean(sh) - F["parts"](s, r, rb)[0]) < 4 * np.std(sh) / np.sqrt(len(sh))


def test_a_perfect_ranking_reaches_the_ceilings():
    _, L, D, st = _data()
    r = F["crank"](D)
    rb = F["strat_mean"](r, st)
    c = ((rb ** 2).sum(0) / (r ** 2).sum(0)).mean()
    assert np.allclose(F["parts"](r, r, rb), (c, 1 - c))


def test_vectorised_bootstrap_matches_the_direct_split():
    rng, L, D, st = _data()
    s, r = F["crank"](rng.normal(size=D.shape) + D), F["crank"](D)
    rb = F["strat_mean"](r, st)
    bs = [rng.integers(0, len(r), len(r)) for _ in range(20)]
    C = np.stack([np.bincount(b, minlength=len(r)) for b in bs]).astype(float)

    def direct(b):
        x = s[b] - s[b].mean(0)
        y = r[b] - r[b].mean(0)
        den = np.sqrt((x ** 2).sum(0) * (y ** 2).sum(0))
        return ((x * rb[b]).sum(0) / den).mean(), ((x * (r - rb)[b]).sum(0) / den).mean()
    assert np.allclose(F["parts_boot"](s, r, rb, C), [direct(b) for b in bs])
