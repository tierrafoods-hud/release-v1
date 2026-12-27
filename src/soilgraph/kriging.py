"""Local ordinary kriging on great-circle distances with an exponential variogram."""
import numpy as np
from scipy.optimize import curve_fit

from .geo import EARTH_KM, haversine
from .graphs import _tree


def exponential(h, nugget, sill, reach):
    return nugget + sill * (1 - np.exp(-h / reach))


def fit_variogram(lonlat, z, rng, max_km=500, n_points=2500, n_bins=20):
    """Nugget, partial sill and range (km), fitted to a binned variogram of random points."""
    pick = rng.choice(len(z), min(len(z), n_points), replace=False)
    p, v = lonlat[pick], z[pick]
    i, j = np.triu_indices(len(pick), 1)
    h = haversine(p[i], p[j])
    near = (h < max_km) & (h > 0)
    gamma = 0.5 * (v[i[near]] - v[j[near]]) ** 2
    edges = np.geomspace(1, max_km, n_bins + 1)
    edges[0] = 0
    which = np.digitize(h[near], edges) - 1
    count = np.bincount(which, minlength=n_bins)[:n_bins]
    use = count >= 30
    mean_h = np.bincount(which, h[near], n_bins)[:n_bins][use] / count[use]
    mean_g = np.bincount(which, gamma, n_bins)[:n_bins][use] / count[use]
    var = z.var()
    try:
        par, _ = curve_fit(exponential, mean_h, mean_g, p0=[var / 3, var / 2, 50], sigma=1 / np.sqrt(count[use]),
                           bounds=([0, 1e-6 * var, 1], [2 * var, 3 * var, max_km]), maxfev=5000)
    except (RuntimeError, ValueError):
        par = np.array([var / 2, var / 2, 50.0])
    return par


def krige(train_xy, z, test_xy, rng, k=30, batch=2000):
    """Prediction and kriging variance of a new observation from the k nearest points."""
    # Points at one location are averaged so the system can be solved.
    sites, inv = np.unique(train_xy, axis=0, return_inverse=True)
    z = np.bincount(inv.ravel(), z) / np.bincount(inv.ravel())
    k = min(k, len(sites))
    nugget, sill, reach = fit_variogram(sites, z, rng)
    dist, near = _tree(sites).query(np.radians(test_xy[:, ::-1]), k)
    dist = dist * EARTH_KM
    mean, variance = np.empty(len(test_xy)), np.empty(len(test_xy))
    for s in range(0, len(test_xy), batch):
        nb = near[s:s + batch]
        p = sites[nb]
        a = np.ones((len(nb), k + 1, k + 1))
        a[:, :k, :k] = sill * np.exp(-haversine(p[:, :, None], p[:, None]) / reach)
        a[:, np.arange(k), np.arange(k)] += nugget + 1e-9 * (nugget + sill)
        a[:, k, k] = 0
        b = np.ones((len(nb), k + 1, 1))
        b[:, :k, 0] = sill * np.exp(-dist[s:s + batch] / reach)
        w = np.linalg.solve(a, b)[..., 0]
        mean[s:s + batch] = (w[:, :k] * z[nb]).sum(1)
        variance[s:s + batch] = nugget + sill - (w * b[..., 0]).sum(1)
    return mean, np.maximum(variance, 0), (nugget, sill, reach)
