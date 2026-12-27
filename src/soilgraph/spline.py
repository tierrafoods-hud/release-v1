"""Mass-preserving equal-area quadratic spline (Bishop et al., 1999)."""
import numpy as np


def fit(upper, lower, y, lam):
    """Spline coefficients for one profile whose layers are sorted and do not overlap."""
    upper, lower, y = (np.asarray(a, float) for a in (upper, lower, y))
    n, thick = len(y), lower - upper
    if n == 1:
        return y.copy(), np.zeros(1), np.zeros(1)
    gap = upper[1:] - lower[:-1]
    r = np.diag(2 * (thick[:-1] + thick[1:]) + 6 * gap)
    r += np.diag(thick[1:-1], 1) + np.diag(thick[1:-1], -1)
    q = np.diff(np.eye(n), axis=0)
    rinv_q = np.linalg.solve(r, q)
    means = np.linalg.solve(np.eye(n) + 6 * n * lam * q.T @ rinv_q, y)
    slope = 6 * rinv_q @ means
    b0, b1 = np.r_[0, slope], np.r_[slope, 0]
    curve = (b1 - b0) / (2 * thick)
    start = means - b0 * thick / 2 - curve * thick ** 2 / 3
    return start, b0, curve


def interval_mean(upper, lower, coef, top, bottom):
    """Mean of the spline over the sampled part of [top, bottom], and the share sampled."""
    start, b0, curve = coef
    a = np.clip(top, upper, lower) - upper
    b = np.clip(bottom, upper, lower) - upper
    area = start * (b - a) + b0 * (b ** 2 - a ** 2) / 2 + curve * (b ** 3 - a ** 3) / 3
    covered = (b - a).sum()
    return (area.sum() / covered if covered > 0 else np.nan), covered / (bottom - top)
