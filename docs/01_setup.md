# Stage 1: setup

## Install

Python 3.11 or later. The results were made with Python 3.13 on Windows 11.

```bash
git clone https://github.com/tierrafoods-hud/release-v1.git
cd release-v1
python -m venv .venv
.venv\Scripts\activate          # Linux or macOS: source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
python -m pytest
```

On Linux, `pip` may fetch a large GPU build of PyTorch. The CPU build is enough:
`pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu`.

R is needed only for `mexico_case/r/ea_spline_generator.R` and the optional check
`tests/compare_ithir.py`. Both use the `ithir` package, which is not on CRAN:
follow https://github.com/brendo1001/ithir.

## Data to download

Stages 3 to 8 run from the tables in `data/`. To run stage 2 as well, download the WoSIS December 2023
snapshot ([doi:10.17027/isric-wdcsoils-20231130](https://doi.org/10.17027/isric-wdcsoils-20231130)) and save the
GeoPackage as `data/raw/wosis_202312.gpkg`, or set the environment variable `WOSIS_GPKG` to its path. The file is
about 3 GB.

Stage 4 reads climate, terrain and land cover over the internet. No account is needed.

## Settings

All settings are in `src/soilgraph/config.py`. The documents for each stage give the reason for each value.
