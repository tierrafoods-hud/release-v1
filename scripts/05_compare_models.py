"""Stage 6. Compare graph networks, forests and kriging in every country.

Five folds, three repeats, holding out locations or whole 2-degree blocks. Finished parts are
kept in data/predictions, so an interrupted run resumes. Then writes results/05_scores.csv
and results/05_paired_differences.csv.

Usage: python scripts/05_compare_models.py [--workers 7]
"""
import argparse
import time

import numpy as np
import pandas as pd
import torch
from joblib import Parallel, delayed

from soilgraph import config as C
from soilgraph import evaluate as E
from soilgraph.models import MODELS, Dataset

OUT = C.DATA / "predictions"
PAIRS = [("sage_knn_carbon", "no_graph"), ("sage_knn", "no_graph"), ("gcn_knn", "no_graph"),
         ("gcn_same_depth", "no_graph"), ("gcn_all_depths", "no_graph"), ("gcn_all_depths_raw_xy", "no_graph"),
         ("forest_embeddings", "random_forest"), ("sage_knn_carbon", "random_forest"),
         ("forest_neighbours", "random_forest"),
         ("forest_kriging", "random_forest"), ("random_forest", "kriging"),
         *[(graph, "forest_kriging") for graph in MODELS if graph.startswith(("gcn", "sage"))]]


def load(country):
    table = pd.read_parquet(C.DATA / "model_table.parquet")
    return E.subsample(table[table["country"] == country], C.MAX_PROFILES)


def run(country, scheme, repeat):
    path = OUT / f"{country.replace(' ', '_')}__{scheme}__{repeat}.parquet"
    done = pd.read_parquet(path) if path.exists() else pd.DataFrame()
    if set(MODELS) <= set(done):
        return
    torch.set_num_threads(1)
    d, start = Dataset.from_table(load(country)), time.time()
    groups = E.groups_for(d, scheme)
    pred = {name: done[name] if name in done else E.out_of_fold(d, model, groups, repeat)
            for name, model in MODELS.items()}
    pd.DataFrame(pred).astype("float32").to_parquet(path, index=False)
    print(f"{country}, {scheme}, repeat {repeat}: {time.time() - start:.0f} s", flush=True)


def paired(y, preds, cells, a, b, n_boot=2000):
    """R2 of a minus R2 of b, with a 95 % interval from resampling 0.5-degree cells."""
    def per_cell(v):
        return np.bincount(cells, v)
    err = {m: per_cell(np.mean([(y - p[m].to_numpy(float)) ** 2 for p in preds], axis=0)) for m in (a, b)}
    n, sy, syy = per_cell(np.ones(len(y))), per_cell(y), per_cell(y ** 2)
    pick = np.random.default_rng(C.SEED).integers(0, len(n), (n_boot, len(n)))
    total = lambda v: v[pick].sum(1)  # noqa: E731
    boot = (total(err[b]) - total(err[a])) / (total(syy) - total(sy) ** 2 / total(n))
    value = (err[b].sum() - err[a].sum()) / (syy.sum() - sy.sum() ** 2 / n.sum())
    return value, *np.percentile(boot, [2.5, 97.5])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=7)
    workers = parser.parse_args().workers
    OUT.mkdir(parents=True, exist_ok=True)
    table = pd.read_parquet(C.DATA / "model_table.parquet")
    n_blocks = {c: E.blocks(t[["longitude", "latitude"]].to_numpy(float)).max() + 1 for c, t in table.groupby("country")}
    size = table.groupby("country").size().sort_values(ascending=False)
    jobs = [(c, s, r) for c in size.index for s in ("location", "block") for r in range(C.N_REPEATS)
            if s == "location" or n_blocks[c] >= C.MIN_BLOCKS]
    Parallel(n_jobs=workers, batch_size=1)(delayed(run)(*j) for j in jobs)

    rows, diffs = [], []
    for country in size.index:
        t = load(country)
        d = Dataset.from_table(t)
        cells = np.unique(np.floor(d.lonlat / 0.5), axis=0, return_inverse=True)[1].ravel()
        for scheme in ("location", "block"):
            files = sorted(OUT.glob(f"{country.replace(' ', '_')}__{scheme}__*.parquet"))
            if not files:
                continue
            preds = [pd.read_parquet(f) for f in files]
            for model in MODELS:
                s = pd.DataFrame([E.scores(d.y, p[model].to_numpy(float)) for p in preds])
                rows.append({"country": country, "scheme": scheme, "model": model, "profiles": t["profile_id"].nunique(),
                             **s.mean(), "r2_log_min": s["r2_log"].min(), "r2_log_max": s["r2_log"].max()})
            for a, b in PAIRS:
                value, low, high = paired(d.y, preds, cells, a, b)
                diffs.append({"country": country, "scheme": scheme, "model": a, "compared_with": b,
                              "r2_gain": value, "low": low, "high": high})
    pd.DataFrame(rows).round(4).to_csv(C.RESULTS / "05_scores.csv", index=False)
    pd.DataFrame(diffs).round(4).to_csv(C.RESULTS / "05_paired_differences.csv", index=False)
    print(pd.DataFrame(rows).pivot_table(index="model", columns=["scheme", "country"], values="r2_log").round(2).to_string())
