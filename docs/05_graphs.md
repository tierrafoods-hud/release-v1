# Stage 5: graph construction and diagnosis

A node is one depth layer of one profile. `src/soilgraph/graphs.py` builds three kinds of edges.

| Edges | Joins |
|---|---|
| radius, all depths | every pair of layers within 10 km, including layers of the same profile |
| radius, same depth | layers of the same depth within 10 km |
| nearest neighbours | each layer to the 8 nearest layers of the same depth at other locations, weighted by exp(-distance / median distance) |

## Can a 10 km graph pass information between places?

`scripts/04_diagnose_graphs.py` counts edges within and between locations. `results/04_graph_diagnosis.csv` has one
row per country and one for the Mexican case study.

In the case study 1,036 of 1,297 locations have no other location within 10 km, and 4,076 of the 5,408 edges join
layers at the same location. At an isolated location the layers form a closed group in which each node has the same
degree. Graph convolution with the usual symmetric normalisation then returns the same average for each of them, for
any weights, so the depths can no longer be told apart. The script confirms this with an untrained layer and random
inputs (`results/04_isolated_embeddings.csv`), and `tests/test_graphs.py` has a small example.

The nearest-neighbour graph avoids both problems: each layer hears from other places, and depths are not mixed.
