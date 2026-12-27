"""Checks on the depth spline."""
import numpy as np

from soilgraph import spline

UP, LOW = np.array([0, 10, 30.]), np.array([10, 30, 60.])


def test_small_lambda_preserves_layer_means():
    y = np.array([30, 15, 5.])
    coef = spline.fit(UP, LOW, y, 1e-9)
    got = [spline.interval_mean(UP, LOW, coef, a, b)[0] for a, b in zip(UP, LOW)]
    assert np.allclose(got, y, atol=1e-5)


def test_constant_profile_stays_constant():
    coef = spline.fit(UP, LOW, np.full(3, 7.), 0.1)
    assert np.isclose(spline.interval_mean(UP, LOW, coef, 5, 15)[0], 7)


def test_spline_is_continuous():
    a, b, c = spline.fit(UP, LOW, np.array([30, 15, 5.]), 0.1)
    d = LOW - UP
    assert np.allclose((a + b * d + c * d ** 2)[:-1], a[1:])


def test_cover_counts_only_sampled_depth():
    coef = spline.fit([0], [20], [4.], 0.1)
    mean, cover = spline.interval_mean(np.array([0.]), np.array([20.]), coef, 15, 30)
    assert mean == 4 and np.isclose(cover, 1 / 3)
