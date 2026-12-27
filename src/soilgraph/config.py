"""Paths and settings shared by every stage. Reasons for each value are in docs/."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
RESULTS = ROOT / "results"
CACHE = DATA / "cache"
# WoSIS file; set WOSIS_GPKG to read it from another place.
WOSIS = Path(os.environ.get("WOSIS_GPKG", DATA / "raw" / "wosis_202312.gpkg"))

SEED = 42

# Stage 2: data selection
PROPERTIES = ["orgc", "clay", "sand", "silt", "phaq"]
POSITION_OK = ["Circa 100 m", "100 m - 1 km"]
MIN_PROFILES = 500
DUPLICATE_KM = 10  # copies of a profile are looked for within this distance
MAX_PER_POINT = 10  # more profiles than this on one point means a placeholder coordinate

# Stage 3: depth harmonisation
DEPTHS = [(0, 5), (5, 15), (15, 30)]
SPLINE_LAMBDA = 0.1
MIN_COVER = 0.5

# Stage 4: model inputs
SOIL = ["clay", "sand", "silt", "phaq"]
CLIMATE = ["temperature", "precipitation"]
TERRAIN = ["elevation", "slope"]
LANDCOVER = ["lc_tree", "lc_shrub", "lc_grass", "lc_crop", "lc_built", "lc_bare", "lc_water_wetland"]
FEATURES = SOIL + CLIMATE + TERRAIN + LANDCOVER + ["depth_mid"]
TARGET = "orgc"

# Stage 5: graphs
RADIUS_KM = 10.0
K_NEIGHBOURS = 8

# Stage 6: evaluation
N_FOLDS = 5
N_REPEATS = 3
BLOCK_DEGREES = 2
MIN_BLOCKS = 10
MAX_PROFILES = 6000
