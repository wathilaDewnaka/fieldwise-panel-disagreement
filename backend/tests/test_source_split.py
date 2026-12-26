"""The released split of a disagreement score by source (field_disagreement/metrics/source_split.py)."""
import numpy as np
import pytest

from field_disagreement.metrics import level_strata, roc_auc, source_split, spearman


def _panel(seed=0, n=300):
    rng = np.random.default_rng(seed)
    y = rng.integers(1, 6, (n, 4)).astype(float)
    return rng, y.mean(1), y.std(1), level_strata(y.mean(1), n_readers=np.full(n, 4))


def test_the_parts_add_up_to_both_statistics():
    rng, _, d, st = _panel()
    x = d + rng.normal(size=len(d))
    o = source_split(x, d, st)
    assert np.isclose(o["level"] + o["within"], spearman(x, d))
    hi = (d >= np.quantile(d, .8)).astype(float)
    a = source_split(x, hi, st, statistic="auc")
    assert np.isclose(a["level"] + a["within"], roc_auc(hi, x) - .5)
    h = source_split(x, d, st, habit_free=d + rng.normal(size=len(d)))
    assert np.isclose(h["level"] + h["habit"] + h["remainder"], spearman(x, d))


def test_the_level_part_is_the_mean_over_permutations_at_equal_level():
    rng, L, d, st = _panel(n=120)
    x = d + rng.normal(size=len(d)); v = []
    for _ in range(3000):
        p = np.empty_like(d); a = np.argsort(st, kind="stable"); p[a] = d[np.lexsort((rng.random(len(d)), st))]
        v.append(spearman(x, p))
    assert abs(np.mean(v) - source_split(x, d, st)["level"]) < .005


@pytest.mark.parametrize("stat", ["spearman", "auc"])
def test_no_function_of_the_level_beats_the_bound_or_scores_within(stat):
    rng, L, d, st = _panel()
    g = d if stat == "spearman" else (d >= np.quantile(d, .8)).astype(float)
    u = np.unique(L, return_inverse=True)[1].ravel()
    for _ in range(200):
        o = source_split(rng.normal(size=u.max() + 1)[u], g, st, statistic=stat)
        assert abs(o["within"]) < 1e-9 and o["total"] <= o["level_only_max"] + 1e-9


def test_strata_and_input_checks():
    st = level_strata(np.arange(20.), groups=np.repeat([0, 1], 10), bin_size=4)
    assert len(np.unique(st)) == 4 and not set(st[:10]) & set(st[10:])
    with pytest.raises(ValueError):
        source_split(np.arange(4.), np.arange(4.), np.zeros(4, int), statistic="auc")
    assert np.isnan(source_split(np.ones(6), np.arange(6.), np.zeros(6, int))["total"])
