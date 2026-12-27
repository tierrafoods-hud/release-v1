"""Folds, scores and the neighbour check shared by stages 6 to 8."""
import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold

from . import config as C
from .models import forest, neighbour_table


def blocks(lonlat):
    b = np.floor(lonlat / C.BLOCK_DEGREES).astype(int)
    return np.unique(b, axis=0, return_inverse=True)[1].ravel()


def groups_for(d, scheme):
    return d.site if scheme == "location" else blocks(d.lonlat)


def folds(groups, repeat):
    return GroupKFold(C.N_FOLDS, shuffle=True, random_state=repeat).split(groups, groups=groups)


def out_of_fold(d, model, groups, repeat):
    pred = np.empty(len(d.y))
    for train, test in folds(groups, repeat):
        pred[test] = model(d, train, test, C.SEED + repeat)
    return pred


def scores(y, pred):
    """R2 and RMSE on the log scale the models use, and in g/kg."""
    raw_y, raw_p = np.expm1(y), np.expm1(pred)
    return {"r2_log": r2_score(y, pred), "rmse_log": mean_squared_error(y, pred) ** 0.5,
            "r2_gkg": r2_score(raw_y, raw_p), "rmse_gkg": mean_squared_error(raw_y, raw_p) ** 0.5}


def neighbour_residual_correlation(d, seed=C.SEED):
    """Correlation between a layer's Random Forest residual and its neighbours' mean residual.

    Residuals come from location-grouped folds. Needs no graph network.
    """
    resid = np.empty(len(d.y))
    for train, test in folds(d.site, 0):
        resid[test] = d.y[test] - forest(seed).fit(d.x[train], d.y[train]).predict(d.x[test])
    copy = type(d)(d.x, resid, d.lonlat, d.depth, d.site)
    mean = np.nanmean(neighbour_table(copy, np.arange(len(resid)))[0], axis=1)
    return float(np.corrcoef(resid, mean)[0, 1])


def subsample(table: pd.DataFrame, n: int, seed=C.SEED) -> pd.DataFrame:
    """Keep n random profiles."""
    ids = np.sort(table["profile_id"].unique())
    if len(ids) > n:
        ids = np.random.default_rng(seed).choice(ids, n, replace=False)
    return table[table["profile_id"].isin(ids)].reset_index(drop=True)
