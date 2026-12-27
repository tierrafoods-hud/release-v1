"""Stage 2. Select soil profile layers from WoSIS.

Writes data/selected_layers.parquet and results/01_selection_log.csv.
"""
import pandas as pd

from soilgraph import config as C
from soilgraph.wosis import filter_layers, read_layers

layers, log = filter_layers(read_layers())
counts = layers.groupby("country")["profile_id"].nunique()
keep = counts[counts >= C.MIN_PROFILES].index
layers = layers[layers["country"].isin(keep)]
log.loc[len(log)] = [f"country has {C.MIN_PROFILES} or more profiles", len(layers), layers["profile_id"].nunique()]

C.RESULTS.mkdir(exist_ok=True)
layers.drop(columns="organic_surface").to_parquet(C.DATA / "selected_layers.parquet", index=False)
log.to_csv(C.RESULTS / "01_selection_log.csv", index=False)
print(log.to_string(index=False))
print(counts[keep].sort_values(ascending=False).to_string())
