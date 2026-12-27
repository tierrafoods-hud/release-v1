# Stage 6: model comparison

`scripts/05_compare_models.py` predicts log(1 + organic carbon) with 13 models in every country.

## Models

| Name | Inputs | Notes |
|---|---|---|
| `depth_mean` | depth | training mean of the layer |
| `kriging` | location | ordinary kriging per depth, 30 nearest points, exponential variogram |
| `random_forest` | covariates | 100 trees, a third of the inputs per split, at least 2 samples per leaf |
| `forest_kriging` | covariates, location | adds kriged out-of-bag residuals to the forest |
| `forest_neighbours` | covariates, carbon and distance of 8 neighbours | after Sekulic et al. (2020) |
| `forest_embeddings` | covariates, self-supervised graph embeddings | first design: 10 km graph, triplet loss, raw coordinates |
| `no_graph` | covariates | neural network with two hidden layers of 64 |
| `gcn_all_depths_raw_xy` | covariates, raw coordinates | GCN on the 10 km graph of all depths |
| `gcn_all_depths` | covariates | the same without coordinates |
| `gcn_same_depth` | covariates | GCN on the 10 km graph of equal depths |
| `gcn_knn` | covariates | GCN on the nearest-neighbour graph |
| `sage_knn` | covariates | GraphSAGE, which keeps a node's own values apart from its neighbours' |
| `sage_knn_carbon` | covariates, neighbour carbon | GraphSAGE that also receives the carbon of neighbours |

`no_graph` has the same layers, width and training as the graph networks. The difference between a graph network and
`no_graph` is therefore the effect of the graph.

## Protocol

- Five folds, three repeats. Folds hold out whole locations (`location`) or whole 2 x 2 degree blocks (`block`).
  Countries with fewer than 10 blocks have no block result.
- R2 is computed on the pooled out-of-fold predictions of a repeat and averaged over the repeats.
- Countries with more than 6,000 profiles are sampled down to 6,000, to limit run time. This affects the USA only, and
  stage 7 uses its full data.
- Networks train for up to 300 epochs with Adam (learning rate 0.01) and stop after 20 epochs without improvement on
  15 % of the training locations.
- Networks get covariates limited to the range seen in training, then standardised.
- No model was tuned. The settings are the same in every country.

One setting changed after a first full run. That run did not limit the covariates, and the networks gave impossible
values in some held-out areas. In one Kenyan fold the class water and wetland was absent from training, so its standard
deviation was zero and its standardised value in the test area was 150 million. The limit was added for all seven
networks, with and without a graph, and all of them were run again. Forests and kriging were not affected.

## Keeping the answer out of the inputs

- Neighbour carbon comes from training layers only, and never from the layer's own location. This also holds while a
  network trains, and carbon from the early-stopping locations is hidden until training ends.
- Covariates of test layers are visible to graph networks through edges. They would be known when a map is made.
- `tests/test_models.py` changes the test carbon and checks that no prediction moves, for each of the 13 models.

## Outputs

- `results/05_scores.csv`: R2 and RMSE on the log scale and in g/kg.
- `results/05_paired_differences.csv`: difference in R2 between two models with a 95 % interval. The interval comes from
  2,000 resamples of 0.5 degree cells, because neighbouring errors are not independent.
