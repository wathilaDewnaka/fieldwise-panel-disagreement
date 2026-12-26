"""The per-field levels of the level-aware evaluation."""
import numpy as np

from backend.domains import field_levels as FL


def test_histogram_level_is_the_mean_rating(tmp_path):
    H = np.zeros((7, 5), np.float32)
    H[:, 0] = 0.5; H[:, 4] = 0.5                      # half rate 1, half rate 5
    np.savez(tmp_path / "x.npz", opinion_fields=H)
    lv = FL.histogram_levels([tmp_path / "x.npz"])["x.npz"]
    assert np.allclose(lv, 3.0)

