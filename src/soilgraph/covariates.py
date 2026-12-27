"""Attach public climate, terrain and land cover data to profile locations.

Sources, licences and credits are listed in data/README.md.
"""
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import rasterio
from rasterio.windows import Window
from scipy.io import netcdf_file

from . import config as C

ERA5 = ("https://wbg-cckp.s3.amazonaws.com/data/era5-x0.25/{v}/era5-x0.25-historical/climatology-{v}-annual-mean"
        "_era5-x0.25_era5-x0.25-historical_climatology_mean_1991-2020.nc")
DEM = ("https://copernicus-dem-90m.s3.amazonaws.com/Copernicus_DSM_COG_30_{ns}_00_{ew}_00_DEM/"
       "Copernicus_DSM_COG_30_{ns}_00_{ew}_00_DEM.tif")
WORLDCOVER = "https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map/ESA_WorldCover_10m_2021_v200_{ns}{ew}_Map.tif"
# WorldCover class codes grouped into the model inputs.
GROUPS = {"lc_tree": [10], "lc_shrub": [20], "lc_grass": [30], "lc_crop": [40], "lc_built": [50],
          "lc_bare": [60, 70, 100], "lc_water_wetland": [80, 90, 95]}
HALF_WINDOW = 16  # 33 x 33 pixels of 10 m, about 330 m across
GDAL = dict(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", GDAL_HTTP_MAX_RETRY="4", GDAL_HTTP_RETRY_DELAY="1",
            GDAL_CACHEMAX=512)


def climate(points: pd.DataFrame) -> pd.DataFrame:
    """1991-2020 mean annual temperature (deg C) and precipitation (mm) of the ERA5 cell."""
    out = pd.DataFrame(index=points.index)
    C.CACHE.mkdir(parents=True, exist_ok=True)
    for var, name in (("tas", "temperature"), ("pr", "precipitation")):
        path = C.CACHE / f"era5_{var}_1991-2020.nc"
        if not path.exists():
            urllib.request.urlretrieve(ERA5.format(v=var), path)
        nc = netcdf_file(path, "r", mmap=False)
        field = next(v for v in nc.variables.values() if len(v.dimensions) == 3).data[0]
        i, j = (np.abs(nc.variables[a].data[None, :] - points[c].to_numpy()[:, None]).argmin(axis=1)
                for a, c in (("lat", "latitude"), ("lon", "longitude")))
        out[name] = field[i, j].astype(float)
    return out


def _tile(lon, lat, size):
    x, y = int(np.floor(lon / size) * size), int(np.floor(lat / size) * size)
    return f"{'N' if y >= 0 else 'S'}{abs(y):02d}", f"{'E' if x >= 0 else 'W'}{abs(x):03d}"


def slope_degrees(z, dx, dy):
    """Horn (1981) slope of the centre of a 3 x 3 window."""
    gx = ((z[0, 2] + 2 * z[1, 2] + z[2, 2]) - (z[0, 0] + 2 * z[1, 0] + z[2, 0])) / (8 * dx)
    gy = ((z[2, 0] + 2 * z[2, 1] + z[2, 2]) - (z[0, 0] + 2 * z[0, 1] + z[0, 2])) / (8 * dy)
    return float(np.degrees(np.arctan(np.hypot(gx, gy))))


def _terrain_tile(url, pts):
    with rasterio.open(url) as src:
        z = src.read(1)
        rows = []
        for idx, lon, lat in pts:
            r, c = src.index(lon, lat)
            # At a tile edge the window moves one cell inward.
            r, c = np.clip(r, 1, z.shape[0] - 2), np.clip(c, 1, z.shape[1] - 2)
            dx, dy = src.res[0] * 111320 * np.cos(np.radians(lat)), src.res[1] * 110574
            rows.append((idx, float(z[r, c]), slope_degrees(z[r - 1:r + 2, c - 1:c + 2], dx, dy)))
    return rows


def _landcover_tile(url, pts):
    with rasterio.open(url) as src:
        rows = []
        for idx, lon, lat in pts:
            r, c = src.index(lon, lat)
            size = 2 * HALF_WINDOW + 1
            r, c = np.clip(r - HALF_WINDOW, 0, src.height - size), np.clip(c - HALF_WINDOW, 0, src.width - size)
            a = src.read(1, window=Window(c, r, size, size))
            valid = max((a > 0).sum(), 1)
            rows.append((idx, *(np.isin(a, codes).sum() / valid for codes in GROUPS.values())))
    return rows


def _by_tile(points, url, size, reader, columns, name, threads=24):
    """Read each tile once. Values are cached by coordinate, so later runs fetch only new points."""
    cache = C.CACHE / name
    cache.mkdir(parents=True, exist_ok=True)
    xy = ["longitude", "latitude"]
    jobs = {}
    for idx, lon, lat in points[xy].itertuples():
        jobs.setdefault(_tile(lon, lat, size), []).append((idx, lon, lat))

    def run(job):
        (ns, ew), pts = job
        path = cache / f"{ns}{ew}.csv"
        known = {(r[0], r[1]): r[2:] for r in pd.read_csv(path).itertuples(index=False)} if path.exists() else {}
        new = [p for p in pts if (p[1], p[2]) not in known]
        if new:
            with rasterio.Env(**GDAL):
                try:
                    rows = reader(url.format(ns=ns, ew=ew), sorted(new, key=lambda p: (-p[2], p[1])))
                except rasterio.errors.RasterioIOError as err:
                    if "404" not in str(err) and "does not exist" not in str(err):
                        raise
                    rows = [(p[0], *[np.nan] * len(columns)) for p in new]  # no tile here (sea)
            where = {p[0]: (p[1], p[2]) for p in new}
            known.update({where[r[0]]: r[1:] for r in rows})
            pd.DataFrame([(*k, *v) for k, v in known.items()], columns=[*xy, *columns]).to_csv(path, index=False)
        return [(p[0], *known[p[1], p[2]]) for p in pts]

    with ThreadPoolExecutor(threads) as pool:
        rows = [r for part in pool.map(run, jobs.items()) for r in part]
    return pd.DataFrame(rows, columns=["idx", *columns]).set_index("idx").reindex(points.index)


def terrain(points):
    return _by_tile(points, DEM, 1, _terrain_tile, C.TERRAIN, "terrain")


def landcover(points):
    return _by_tile(points, WORLDCOVER, 3, _landcover_tile, list(GROUPS), "landcover")
