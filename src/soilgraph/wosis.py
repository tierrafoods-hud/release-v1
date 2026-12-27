"""Read and filter profile layers from the WoSIS December 2023 snapshot."""
import sqlite3

import pandas as pd

from . import config as C
from .geo import haversine


def read_layers(path=C.WOSIS) -> pd.DataFrame:
    """One row per WoSIS layer that has every property in config.PROPERTIES."""
    # immutable=1 stops SQLite writing side files next to the source.
    con = sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro&immutable=1", uri=True)
    keep = ("layer_id, profile_id, upper_depth, lower_depth, organic_surface, dataset_id, "
            "country_name AS country, longitude, latitude, positional_uncertainty, date, licence")
    table = pd.read_sql(f"SELECT {keep}, value_avg AS orgc FROM wosis_202312_orgc", con)
    for prop in C.PROPERTIES[1:]:
        values = pd.read_sql(f"SELECT layer_id, value_avg AS {prop} FROM wosis_202312_{prop}", con)
        table = table.merge(values.drop_duplicates("layer_id"), on="layer_id")
    con.close()
    return table.drop_duplicates("layer_id").reset_index(drop=True)


def filter_layers(layers: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Apply the selection rules in order. Also returns the count left after each rule."""
    rules = [
        ("mineral layer, not organic surface", lambda d: ~d["organic_surface"].astype(str).str.lower().isin(["t", "true", "1"])),
        ("valid depths, starting above 30 cm", lambda d: (d["lower_depth"] > d["upper_depth"]) & (d["upper_depth"].between(0, 29))),
        ("location known to 1 km or better", lambda d: d["positional_uncertainty"].isin(C.POSITION_OK)),
        ("clay + sand + silt within 90-110 %", lambda d: d[["clay", "sand", "silt"]].sum(axis=1).between(90, 110)),
        ("organic carbon 0-580 g/kg, pH 2-12", lambda d: d["orgc"].between(0, 580) & d["phaq"].between(2, 12)),
    ]
    log = [("layers with all five properties", len(layers), layers["profile_id"].nunique())]
    for name, rule in rules:
        layers = layers[rule(layers)]
        log.append((name, len(layers), layers["profile_id"].nunique()))
    for name, drop in (("not a copy of another profile", duplicate_profiles), ("not on a placeholder coordinate", placeholder_profiles)):
        layers = layers[~layers["profile_id"].isin(drop(layers))]
        log.append((name, len(layers), layers["profile_id"].nunique()))
    return layers.reset_index(drop=True), pd.DataFrame(log, columns=["rule", "layers", "profiles"])


def duplicate_profiles(layers: pd.DataFrame) -> set:
    """Later copies of a profile that several source databases contributed.

    A copy has the same depths and the same values (to 0.1) within DUPLICATE_KM.
    """
    values = ["upper_depth", "lower_depth", *C.PROPERTIES]
    layers = layers.sort_values(["profile_id", "upper_depth", "lower_depth"])
    rounded = layers[values].astype(float).round(1)
    text = rounded.astype(str).agg("|".join, axis=1).groupby(layers["profile_id"]).agg(";".join)
    site = layers.drop_duplicates("profile_id").set_index("profile_id")[["longitude", "latitude"]]
    copies = set()
    for _, ids in text.groupby(text):
        if len(ids) == 1:
            continue
        kept = []
        for pid in ids.index:
            here = site.loc[pid].to_numpy(float)
            if any(haversine(here, k) < C.DUPLICATE_KM for k in kept):
                copies.add(pid)
            else:
                kept.append(here)
    return copies


def placeholder_profiles(layers: pd.DataFrame) -> set:
    """Profiles on a point (to 0.001 degree) shared by more than MAX_PER_POINT profiles."""
    p = layers.drop_duplicates("profile_id")
    n = p.groupby([p["longitude"].round(3), p["latitude"].round(3)])["profile_id"].transform("size")
    return set(p.loc[n > C.MAX_PER_POINT, "profile_id"])
