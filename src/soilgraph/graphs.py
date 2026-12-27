"""Build graphs that join soil profile layers. Edges are (source, target, km) triples."""
import numpy as np
from sklearn.neighbors import BallTree

from .geo import EARTH_KM


def _tree(lonlat):
    return BallTree(np.radians(lonlat[:, ::-1]), metric="haversine")


def radius_edges(lonlat, radius_km, depth=None):
    """Join every pair of layers within radius_km. With depth, only layers of the same depth."""
    groups = [np.arange(len(lonlat))] if depth is None else [np.flatnonzero(depth == d) for d in np.unique(depth)]
    src, dst, km = [], [], []
    for idx in groups:
        near, dist = _tree(lonlat[idx]).query_radius(np.radians(lonlat[idx, ::-1]), radius_km / EARTH_KM,
                                                     return_distance=True)
        target = np.repeat(np.arange(len(idx)), [len(a) for a in near])
        source, d = np.concatenate(near), np.concatenate(dist) * EARTH_KM
        keep = source != target
        src.append(idx[source[keep]]), dst.append(idx[target[keep]]), km.append(d[keep])
    return np.concatenate(src), np.concatenate(dst), np.concatenate(km)


def knn_edges(lonlat, depth, k, sources=None):
    """Join each layer to its k nearest layers of the same depth at another location.

    sources: optional mask. Only these layers may send messages.
    """
    sources = np.ones(len(lonlat), bool) if sources is None else sources
    site = np.unique(lonlat, axis=0, return_inverse=True)[1].ravel()
    src, dst, km = [], [], []
    for d in np.unique(depth):
        to, frm = np.flatnonzero(depth == d), np.flatnonzero((depth == d) & sources)
        if len(frm) == 0:
            continue
        extra = min(len(frm), k + np.bincount(site[frm]).max())
        dist, near = _tree(lonlat[frm]).query(np.radians(lonlat[to, ::-1]), extra)
        near = frm[near]
        other = site[near] != site[to][:, None]
        keep = other & (np.cumsum(other, axis=1) <= k)
        row, col = np.nonzero(keep)
        src.append(near[row, col]), dst.append(to[row]), km.append(dist[row, col] * EARTH_KM)
    return np.concatenate(src), np.concatenate(dst), np.concatenate(km)


def diagnose(lonlat, radius_km):
    """Counts that show whether a radius graph can pass information between places."""
    sites, site = np.unique(lonlat, axis=0, return_inverse=True)
    site = site.ravel()
    src, dst, _ = radius_edges(lonlat, radius_km)
    once = src < dst
    same = site[src] == site[dst]
    linked = np.zeros(len(sites), bool)
    linked[site[dst[~same]]] = True
    nearest = _tree(sites).query(np.radians(sites[:, ::-1]), 2)[0][:, 1] * EARTH_KM
    return {"locations": len(sites), "layers": len(lonlat), "edges": int(once.sum()),
            "edges_within_location": int((once & same).sum()),
            "locations_without_neighbour": int((~linked).sum()),
            "share_without_neighbour": float((~linked).mean()),
            "median_nearest_km": float(np.median(nearest))}
