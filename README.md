# When does a spatial graph help to predict soil organic carbon?

Code, data and results for a paper prepared for *Computers & Geosciences*. Graph neural networks can use soil profiles
where they are, without a grid. This repository tests whether the graph adds anything to the covariates, on profiles
from 14 countries in the WoSIS database, and under which conditions.

| | |
|---|---|
| Developers | Emmanuel Papadakis, Gulger Mallik, Ahmed Aman Ibrahim (University of Huddersfield) |
| Contact | George Baryannis, g.bargiannis@hud.ac.uk |
| Language | Python 3.11 or later, tested with 3.13. R only for two optional steps |
| Hardware | standard desktop or laptop, no graphics card |
| Licence | code: [GPL-3.0](LICENSE), copyright University of Huddersfield; data: [terms of each source](data/README.md) |

## Quick start

```bash
git clone https://github.com/tierrafoods-hud/release-v1.git
cd release-v1
python -m venv .venv
.venv\Scripts\activate            # Linux or macOS: source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
python -m pytest                  # a minute or two
python scripts/08_figures_tables.py   # figures and quoted numbers from the saved results
```

`python run_all.py` repeats stages 3 to 8 from the tables in `data/`. Stage 6 reuses the predictions in
`data/predictions/` and stage 7 the rows in `data/stage7/`; delete those folders to compute everything again.

## Stages

The stages are being added one commit at a time, so links and commands for later stages do not work yet.

| Stage | Script | Explained in |
|---|---|---|
| 1. Setup | | [docs/01_setup.md](docs/01_setup.md) |
| 2. Data selection | `scripts/01_select_profiles.py` | [docs/02_data_selection.md](docs/02_data_selection.md) |
| 3. Depth harmonisation | `scripts/02_harmonise_depths.py` | [docs/03_depth_harmonisation.md](docs/03_depth_harmonisation.md) |
| 4. Feature engineering | `scripts/03_add_covariates.py` | [docs/04_feature_engineering.md](docs/04_feature_engineering.md) |
| 5. Graph construction and diagnosis | `scripts/04_diagnose_graphs.py` | [docs/05_graphs.md](docs/05_graphs.md) |
| 6. Model comparison | `scripts/05_compare_models.py` | [docs/06_model_comparison.md](docs/06_model_comparison.md) |
| 7. When a graph helps | `scripts/06_when_graphs_help.py` | [docs/07_when_a_graph_helps.md](docs/07_when_a_graph_helps.md) |
| 8. Uncertainty, figures and tables | `scripts/07_...`, `scripts/08_...` | [docs/08_uncertainty_figures_tables.md](docs/08_uncertainty_figures_tables.md) |
| Mexican case study | `mexico_case/src/` | [docs/09_mexico_case_study.md](docs/09_mexico_case_study.md) |

## Layout

```
src/soilgraph/   functions used by the stages
scripts/         one script per stage
data/            tables made by stages 2 to 4, and saved predictions
results/         tables and figures
mexico_case/     tables, code and outputs of the Mexican case study
tests/           checks of the spline, graphs, models and intervals
docs/            one document per stage
```

## Use on other data

Make a table with the columns of `data/model_table.parquet` (see [data/README.md](data/README.md)) and run stages 5 to 8.
Column names and settings are in `src/soilgraph/config.py`. The models should be trained again for each region.

## Citation and funding

See [CITATION.cff](CITATION.cff), and cite the data sources in [data/README.md](data/README.md). Funded by Innovate UK,
project reference 10121892.
