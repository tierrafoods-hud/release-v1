"""Stage 5. Can a 10 km graph pass information between places?

Counts edges and isolated locations per country and for the Mexican case study, then checks
that a GCN on that graph gives all layers of an isolated location the same embedding.
Writes results/04_graph_diagnosis.csv and results/04_isolated_embeddings.csv.
"""
import sys

import numpy as np
import pandas as pd
import torch

from soilgraph import config as C
from soilgraph.graphs import diagnose, radius_edges
from soilgraph.models import adjacency, gcn_layer

sys.path.insert(0, str(C.ROOT / "mexico_case" / "src"))
from dataset import df as case  # noqa: E402

table = pd.read_parquet(C.DATA / "model_table.parquet")
sets = {"Mexico case study": case, **dict(list(table.groupby("country")))}
rows = [{"dataset": name, **diagnose(t[["longitude", "latitude"]].to_numpy(float), C.RADIUS_KM)}
        for name, t in sets.items()]
out = pd.DataFrame(rows).round(3)
out.to_csv(C.RESULTS / "04_graph_diagnosis.csv", index=False)
print(out.to_string(index=False))

rows = []
for name in ("Mexico case study", "Mexico"):
    lonlat = sets[name][["longitude", "latitude"]].to_numpy(float)
    site = np.unique(lonlat, axis=0, return_inverse=True)[1].ravel()
    src, dst, _ = radius_edges(lonlat, C.RADIUS_KM)
    linked = np.isin(site, site[dst[site[src] != site[dst]]])
    torch.manual_seed(C.SEED)
    x, adj = torch.randn(len(site), 16), adjacency(src, dst, len(site), "gcn")
    with torch.no_grad():
        z = pd.DataFrame(gcn_layer(16, 8)(x, adj).numpy())
    spread = (z.groupby(site).max() - z.groupby(site).min()).max(axis=1)
    layers = np.bincount(site)
    alone = ~pd.Series(linked).groupby(site).any().to_numpy() & (layers > 1)
    rows.append({"dataset": name, "isolated_locations_with_2_or_more_layers": int(alone.sum()),
                 "of_which_all_layers_get_one_embedding": int((spread[alone] < 1e-5).sum())})
out = pd.DataFrame(rows)
out.to_csv(C.RESULTS / "04_isolated_embeddings.csv", index=False)
print(out.to_string(index=False))
