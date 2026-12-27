"""Stage 4. Add climate, terrain and land cover to the harmonised layers.

Reads data/harmonised_layers.parquet. Writes data/model_table.parquet and
results/03_covariate_log.csv. Needs an internet connection on the first run.
"""
import pandas as pd

from soilgraph import config as C
from soilgraph import covariates as cov

layers = pd.read_parquet(C.DATA / "harmonised_layers.parquet")
points = layers[["longitude", "latitude"]].drop_duplicates().sort_values(["longitude", "latitude"]).reset_index(drop=True)
print(len(points), "locations", flush=True)
for part in (cov.climate, cov.terrain, cov.landcover):
    points = points.join(part(points[["longitude", "latitude"]]))
    print(part.__name__, "done", flush=True)

table = layers.merge(points, on=["longitude", "latitude"], how="left", validate="many_to_one")
missing = table[C.FEATURES].isna().any(axis=1)
log = pd.concat([table.groupby("country").size().rename("layers"),
                 missing.groupby(table["country"]).sum().rename("dropped_missing_covariate"),
                 (table["lc_water_wetland"] > 0.5).groupby(table["country"]).sum().rename("mostly_water_or_wetland")], axis=1)
table = table[~missing].reset_index(drop=True)
table.to_parquet(C.DATA / "model_table.parquet", index=False)
log.to_csv(C.RESULTS / "03_covariate_log.csv")
print(log.to_string())
print(table[C.FEATURES].describe().T.round(2).to_string())
