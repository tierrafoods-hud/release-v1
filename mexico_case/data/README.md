# Data

## Source

All soil data are derived from the **WoSIS snapshot – December 2023** (ISRIC – World Soil Information):

- Dataset: Calisto, L., de Sousa, L. M., Batjes, N. H. (2023). *Standardised soil profile data for the
  world (WoSIS snapshot – December 2023)*. ISRIC Data Hub. https://doi.org/10.17027/isric-wdcsoils-20231130
- Catalogue entry and download:
  https://data.isric.org/srv/eng/catalog.search#/metadata/e50f84e1-aa5b-49cb-bd6b-cd581232a2ec
- Methodology: Batjes, N. H., Calisto, L., de Sousa, L. M. (2024). Providing quality-assessed and
  standardised soil data to support global mapping and modelling (WoSIS snapshot 2023).
  *Earth System Science Data*, 16, 4735–4765. https://doi.org/10.5194/essd-16-4735-2024

**Licence.** The data provider sets the licence of each WoSIS profile (CC-BY or CC-BY-NC). The derived
files below carry the same per-profile terms. Profiles under CC-BY-NC may not be used commercially.
The GPL-3.0 licence of this repository applies to the code only.

The environmental covariates attached to each profile come from:

- Climate (mean annual near-surface air temperature and precipitation, 1991–2020): World Bank Climate
  Change Knowledge Portal, ERA5 0.25° collection (`era5-x0.25`), CC BY 4.0. Original data: ECMWF,
  Copernicus Climate Data Store.
- Land cover: MODIS MCD12Q1 Land Cover Type, IGBP classification (`landcover`).
- Ecoregions: CONABIO biotic regionalisation of Mexico (`zone_number`, `zone_name`, `ecoregion_type`).
- Slope: CONABIO (`slopemean`). Soil type: INIFAP and CONABIO (`soil_type`).
- Bedrock (`bedrock`) and coarse fragments (`cfr`): the original source is not recorded in the project files.

The paper gives the full references.

**Terms of the CONABIO layers.** CONABIO distributes the slope and soil type layers under CC BY-NC 2.5 MX, which
allows sharing and adaptation with credit and for non-commercial use. This repository holds only the value at each
profile location, not the layers. Please credit CONABIO and INIFAP when you use these columns.

## Files in `processed/`

| File | Rows | Profiles | Target |
|---|---|---|---|
| `Mexico_standardized_cfvo_orgc.csv` | 10,016 | 3,326 | `orgc`: organic carbon (g/kg) |
| `Mexico_standardized_cfvo_tceq.csv` | 5,635 | 1,872 | `tceq`: carbonate, as calcium carbonate equivalent (g/kg of CaCO3) |

Each row is one harmonised depth layer (`depth_category` = `0_5`, `5_15` or `15_30` cm) of one soil
profile (`profile_id`). Rows with missing values are removed by the modelling scripts, which leaves
6,024 rows / 2,002 profiles (ORGC) and 3,898 rows / 1,297 profiles (TCEQ).

| Column | Description | Unit |
|---|---|---|
| `profile_id` | WoSIS profile identifier | – |
| `depth_category` | harmonised layer | cm |
| `date` | sampling date | – |
| `longitude`, `latitude` | profile location (WGS84) | degrees |
| `clay`, `sand`, `silt` | particle-size fractions | % |
| `elcosp` | electrical conductivity of saturated paste (ORGC file only) | dS/m |
| `phaq` | pH in water | – |
| `orgc` / `tceq` | organic carbon / carbonate as calcium carbonate equivalent | g/kg of carbon / g/kg of CaCO3 |
| `soil_type` | soil unit name (Spanish), as in the source data | – |
| `slopemean` | mean terrain slope at the profile location | as in source layer |
| `bedrock` | bedrock type | – |
| `cfr` | coarse fragments | % volume |
| `temperature`, `precipitation` | 1991–2020 mean annual climate of the 0.25° grid cell containing the profile; empty where the sampling date is missing | °C, mm/year |
| `ecoregion_type`, `zone_number`, `zone_name` | CONABIO biotic region | – |
| `landcover` | MODIS IGBP land-cover class | – |

`data/mexico.geojson` (state boundaries) is used only to draw the maps.

## What can be regenerated

| Step | In this repository |
|---|---|
| depth harmonisation | `r/ea_spline_generator.R` |
| temperature and precipitation | `src/extract_climate.py` |
| land cover, ecoregion, slope, soil type, bedrock, coarse fragments | values only, no extraction script |

The tables cannot be rebuilt in full from the raw sources, but every result of the case study can be reproduced from
them. The analysis of 14 countries in the rest of the repository has no such gap: all its inputs are extracted by
`scripts/01` to `scripts/03`.
