"""Checks on graph construction."""
import numpy as np
import torch
from torch_geometric.nn import GCNConv

from soilgraph import graphs

# Two sites 5.6 km apart with two depths each, and one isolated site.
LONLAT = np.array([[0, 0], [0, 0], [0, .05], [0, .05], [3, 3], [3, 3]], float)
DEPTH = np.array(["a", "b"] * 3)


def test_radius_edges_and_counts():
    src, dst, km = graphs.radius_edges(LONLAT, 10)
    assert len(src) == 14 and km.max() < 10
    d = graphs.diagnose(LONLAT, 10)
    assert (d["edges"], d["edges_within_location"], d["locations_without_neighbour"]) == (7, 3, 1)


def test_same_depth_only():
    src, dst, _ = graphs.radius_edges(LONLAT, 10, DEPTH)
    assert (DEPTH[src] == DEPTH[dst]).all() and len(src) == 4


def test_knn_skips_own_location_and_hidden_sources():
    allowed = np.array([1, 1, 0, 0, 1, 1], bool)
    src, dst, _ = graphs.knn_edges(LONLAT, DEPTH, 1, allowed)
    assert allowed[src].all() and (DEPTH[src] == DEPTH[dst]).all()
    assert (LONLAT[src] != LONLAT[dst]).any(axis=1).all()


def test_gcn_gives_isolated_profile_one_embedding():
    """The reason the first graph design could not separate depths."""
    src, dst, _ = graphs.radius_edges(LONLAT, 10)
    torch.manual_seed(0)
    out = GCNConv(3, 4)(torch.randn(6, 3), torch.tensor(np.stack([src, dst])))
    assert torch.allclose(out[4], out[5], atol=1e-6)
