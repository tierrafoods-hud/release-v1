"""Stage 7. Find the conditions under which a graph helps.

density     thins the profiles of the USA from 28,509 to 1,000
simulation  real Mexican locations and covariates, with simulated carbon whose spatial
            pattern has a known strength and range
Both also record the neighbour residual correlation, a check that needs only a Random Forest.
Writes results/06_density.csv, results/06_simulation.csv and results/06_neighbour_check.csv.

Usage: python scripts/06_when_graphs_help.py [--workers 7]
"""
import argparse

import numpy as np
import pandas as pd
import torch
from joblib import Parallel, delayed

from soilgraph import config as C
from soilgraph import evaluate as E
from soilgraph.graphs import EARTH_KM, diagnose
from soilgraph.models import MODELS, Dataset, forest

NAMES = ["kriging", "random_forest", "forest_kriging", "forest_neighbours", "no_graph", "sage_knn", "sage_knn_carbon"]
OUT = C.DATA / "stage7"


def country(name):
    t = pd.read_parquet(C.DATA / "model_table.parquet")
    return t[t["country"] == name].reset_index(drop=True)


def measure(d, seed):
    torch.set_num_threads(1)
    row = {"neighbour_residual_correlation": E.neighbour_residual_correlation(d),
           "median_nearest_km": diagnose(d.lonlat, C.RADIUS_KM)["median_nearest_km"]}
    for name in NAMES:
        row[name] = E.scores(d.y, E.out_of_fold(d, MODELS[name], d.site, seed))["r2_log"]
    return row


def keep(path, fn):
    """Run fn once and store its row, so that an interrupted run resumes."""
    if not path.exists():
        pd.DataFrame([fn()]).to_csv(path, index=False)
        print(path.stem, flush=True)
    return pd.read_csv(path)


def density(n, seed):
    def fn():
        t = E.subsample(country("United States of America"), n, C.SEED + seed)
        return {"profiles": t["profile_id"].nunique(), "sample": seed, **measure(Dataset.from_table(t), seed)}
    return keep(OUT / f"density_{n}_{seed}.csv", fn)


def simulate(share, reach, seed):
    """40 % of the variance from covariates, `share` from a spatial field, the rest is noise."""
    def fn():
        rng = np.random.default_rng([C.SEED, seed])
        real = Dataset.from_table(E.subsample(country("Mexico"), 2000, C.SEED + seed))
        unit = lambda v: (v - v.mean()) / v.std()  # noqa: E731
        trend = unit(forest(seed).fit(real.x, real.y).predict(real.x))
        sites = np.unique(real.lonlat, axis=0)
        lon, lat = np.radians(sites).T
        xyz = EARTH_KM * np.c_[np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)]
        gap = np.linalg.norm(xyz[:, None] - xyz[None], axis=-1)
        cov = np.exp(-gap / reach) + 1e-8 * np.eye(len(sites))
        field = unit((np.linalg.cholesky(cov) @ rng.normal(size=len(sites)))[real.site])
        y = np.sqrt(0.4) * trend + np.sqrt(share) * field + np.sqrt(0.6 - share) * rng.normal(size=len(trend))
        d = Dataset(real.x, y, real.lonlat, real.depth, real.site)
        return {"spatial_share": share, "range_km": reach, "sample": seed, **measure(d, seed)}
    return keep(OUT / f"simulation_{share}_{reach}_{seed}.csv", fn)


def check(name):
    def fn():
        t = E.subsample(country(name), C.MAX_PROFILES)
        d = Dataset.from_table(t)
        return {"country": name, "neighbour_residual_correlation": E.neighbour_residual_correlation(d),
                **diagnose(d.lonlat, C.RADIUS_KM)}
    return keep(OUT / f"check_{name.replace(' ', '_')}.csv", fn)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=7)
    OUT.mkdir(parents=True, exist_ok=True)
    names = pd.read_parquet(C.DATA / "model_table.parquet", columns=["country"])["country"].unique()
    jobs = {"06_density": [delayed(density)(n, s) for n in (10**6, 16000, 8000, 4000, 2000, 1000)
                           for s in range(3 if n <= 8000 else 1)],
            "06_simulation": [delayed(simulate)(share, reach, s) for share in (0.0, 0.2, 0.4)
                              for reach in ((100,) if share == 0 else (5, 20, 100, 300)) for s in range(3)],
            "06_neighbour_check": [delayed(check)(n) for n in names]}
    flat = [j for part in jobs.values() for j in part]
    done = iter(Parallel(n_jobs=parser.parse_args().workers, batch_size=1)(flat))
    for name, part in jobs.items():
        table = pd.concat([next(done) for _ in part])
        table.round(4).to_csv(C.RESULTS / f"{name}.csv", index=False)
        print(table.round(3).to_string(index=False))
