"""Stage 3. Convert sampled layers to 0-5, 5-15 and 15-30 cm with equal-area splines.

Reads data/selected_layers.parquet. Writes data/harmonised_layers.parquet and
results/02_harmonisation_log.csv.
"""
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from soilgraph import config as C
from soilgraph import spline

layers = pd.read_parquet(C.DATA / "selected_layers.parquet").sort_values(["profile_id", "upper_depth", "lower_depth"])
site = ["profile_id", "country", "longitude", "latitude", "date", "dataset_id", "licence"]


def harmonise(profiles: list[pd.DataFrame]) -> tuple[list[dict], int]:
    rows, overlapping = [], 0
    for p in profiles:
        upper, lower = p["upper_depth"].to_numpy(float), p["lower_depth"].to_numpy(float)
        if (upper[1:] < lower[:-1]).any():
            overlapping += 1  # layers that overlap cannot be fitted
            continue
        base = p.iloc[0][site].to_dict()
        coef = {v: spline.fit(upper, lower, p[v], C.SPLINE_LAMBDA) for v in C.PROPERTIES}
        for top, bottom in C.DEPTHS:
            row = dict(base, depth=f"{top}_{bottom}", depth_mid=(top + bottom) / 2)
            for v in C.PROPERTIES:
                mean, cover = spline.interval_mean(upper, lower, coef[v], top, bottom)
                # Splines can overshoot, so results stay inside the sampled range.
                row[v] = np.clip(mean, p[v].min(), p[v].max())
            if cover >= C.MIN_COVER:
                rows.append(row)
    return rows, overlapping


profiles = [p for _, p in layers.groupby("profile_id", sort=False)]
parts = Parallel(n_jobs=-2)(delayed(harmonise)(profiles[i:i + 1000]) for i in range(0, len(profiles), 1000))
rows, overlapping = [r for part, _ in parts for r in part], sum(n for _, n in parts)
out = pd.DataFrame(rows)
counts = out.groupby("country")["profile_id"].nunique()
out = out[out["country"].isin(counts[counts >= C.MIN_PROFILES].index)].reset_index(drop=True)
out.to_parquet(C.DATA / "harmonised_layers.parquet", index=False)
log = out.groupby("country").agg(profiles=("profile_id", "nunique"), layers=("depth", "size"),
                                 median_orgc=("orgc", "median")).sort_values("profiles", ascending=False)
log.round(2).to_csv(C.RESULTS / "02_harmonisation_log.csv")
print(f"profiles skipped for overlapping layers: {overlapping}")
print(log.round(2).to_string())
