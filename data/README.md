# Data

The licence of this repository covers its code. The data keep the terms of their sources.

## Files

| File | Made by | Content |
|---|---|---|
| `selected_layers.parquet` | `scripts/01_select_profiles.py` | WoSIS layers that pass the selection rules |
| `harmonised_layers.parquet` | `scripts/02_harmonise_depths.py` | the same profiles at 0-5, 5-15 and 15-30 cm |
| `model_table.parquet` | `scripts/03_add_covariates.py` | harmonised layers with climate, terrain and land cover |
| `predictions/` | `scripts/05_compare_models.py` | out-of-fold predictions on the log(1 + g/kg) scale, rows in the order of `load()` in that script |
| `stage7/` | `scripts/06_when_graphs_help.py` | one row per density, simulation or country run |

`data/raw/` (WoSIS download) and `data/cache/` (climate files and tile values) are not in git.

## Columns of `model_table.parquet`

| Column | Unit | Meaning |
|---|---|---|
| `profile_id`, `country`, `date`, `dataset_id` | | WoSIS identifiers and source database |
| `licence` | | licence the data provider set for the profile |
| `longitude`, `latitude` | degrees | WGS84 |
| `depth`, `depth_mid` | cm | standard layer and its midpoint |
| `orgc` | g/kg | organic carbon, the target |
| `clay`, `sand`, `silt` | % | particle size fractions |
| `phaq` | | pH in water |
| `temperature`, `precipitation` | deg C, mm/year | 1991-2020 means |
| `elevation`, `slope` | m, degrees | Copernicus DEM |
| `lc_*` | share, 0-1 | land cover within about 330 m of the profile |

## Sources and credits

| Source | Terms | Credit |
|---|---|---|
| WoSIS snapshot, December 2023, [doi:10.17027/isric-wdcsoils-20231130](https://doi.org/10.17027/isric-wdcsoils-20231130) | set per profile, see `licence` | Calisto, de Sousa and Batjes (2023), ISRIC; Batjes et al. (2024), [doi:10.5194/essd-16-4735-2024](https://doi.org/10.5194/essd-16-4735-2024) |
| ERA5, 0.25 degree, World Bank Climate Change Knowledge Portal | CC BY 4.0 | ECMWF, Copernicus Climate Data Store, World Bank |
| Copernicus DEM GLO-90 | free licence with attribution, see the [AWS registry entry](https://registry.opendata.aws/copernicus-dem/) | (c) DLR e.V. 2010-2014 and (c) Airbus Defence and Space GmbH 2014-2018, provided under Copernicus by the European Union and ESA; all rights reserved |
| ESA WorldCover 2021 v200, [doi:10.5281/zenodo.7254221](https://doi.org/10.5281/zenodo.7254221) | CC BY 4.0 | (c) ESA WorldCover project / contains modified Copernicus Sentinel data (2021) processed by the ESA WorldCover consortium |

One in five selected profiles, including almost all of those from Mexico, is CC BY-NC. These may not be used commercially.
Filter on the `licence` column to work without them.

The tables behind the Mexican case study are described in [mexico_case/data/README.md](../mexico_case/data/README.md).
