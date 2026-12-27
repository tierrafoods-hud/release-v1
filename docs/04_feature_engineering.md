# Stage 4: feature engineering

`scripts/03_add_covariates.py` reads public data at each profile location. Credits and licences are in
[data/README.md](../data/README.md).

| Input | Source | How it is read |
|---|---|---|
| temperature, precipitation | ERA5, 0.25 degree, 1991-2020 annual means | value of the grid cell that contains the profile |
| elevation, slope | Copernicus DEM GLO-90 | cell value; Horn (1981) slope from the 3 x 3 cells around it |
| land cover shares | ESA WorldCover 2021, 10 m | share of tree, shrub, grass, crop, built, bare and water or wetland in 33 x 33 cells |

Clay, sand, silt, pH and the layer midpoint complete the 16 inputs. Organic carbon is never an input, except where a
model is given the carbon of other, training locations (stage 6).

## Choices

- Land cover is read as shares within about 330 m. A single cell can miss the profile by a pixel, which is a likely
  reason why the MODIS layer in the Mexican case study labels 13 % of its layers as water.
- Only global sources are used, so that every country has the same inputs. National soil maps are left out.

## Limits

- ERA5 cells are about 28 km wide and miss local climate in mountains.
- Land cover is from 2021, but many profiles are decades older.
- The terrain model is a surface model, so forest canopy and buildings affect elevation and slope.

Tile values are cached in `data/cache/` by coordinate. An interrupted run continues where it stopped.
