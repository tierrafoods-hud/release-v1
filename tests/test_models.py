"""Checks that no model sees the carbon it is asked to predict."""
import numpy as np
import pytest

from soilgraph import config as C
from soilgraph.kriging import krige
from soilgraph.models import MODELS, Dataset, standardise


def toy(seed=0, n=60):
    rng = np.random.default_rng(seed)
    lonlat = np.repeat(rng.uniform(0, 1, (n, 2)), 3, axis=0)
    x = rng.normal(size=(3 * n, len(C.FEATURES)))
    return Dataset(x, x[:, 0] + rng.normal(0, .1, 3 * n), lonlat, np.tile(["a", "b", "c"], n), np.repeat(np.arange(n), 3))


@pytest.mark.parametrize("name", MODELS)
def test_changing_test_carbon_does_not_change_predictions(name):
    d = toy()
    train, test = np.flatnonzero(d.site < 45), np.flatnonzero(d.site >= 45)
    before = MODELS[name](d, train, test, 1)
    d.y = d.y.copy()
    d.y[test] = 99
    assert np.allclose(before, MODELS[name](d, train, test, 1))


def test_kriging_returns_the_mean_without_spatial_pattern():
    rng = np.random.default_rng(0)
    xy, z = rng.uniform(0, 5, (400, 2)), rng.normal(5, 1, 400)
    mean, var, _ = krige(xy, z, rng.uniform(0, 5, (50, 2)), rng)
    assert abs(mean.mean() - 5) < 0.3 and (var > 0.5).all()


def test_kriging_follows_a_smooth_surface():
    rng = np.random.default_rng(0)
    xy, new = rng.uniform(0, 5, (400, 2)), rng.uniform(1, 4, (50, 2))
    f = lambda p: np.sin(p[:, 0]) + p[:, 1]  # noqa: E731
    assert np.corrcoef(krige(xy, f(xy), new, rng)[0], f(new))[0, 1] > 0.98


def test_a_covariate_absent_from_training_does_not_blow_up():
    x = np.zeros((100, 1))
    x[90:] = 1
    assert np.abs(standardise(x, np.arange(90))).max() < 10
