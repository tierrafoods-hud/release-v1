"""Models compared in stage 6. All predict log(1 + organic carbon).

Each function takes (d, train, test, seed), where d is the Dataset and train and test are
row numbers, and returns predictions for the test rows.
"""
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GroupShuffleSplit
from torch import nn
from torch_geometric.nn import GCNConv, SAGEConv

from . import config as C
from .graphs import knn_edges, radius_edges
from .kriging import krige


@dataclass
class Dataset:
    x: np.ndarray       # covariates
    y: np.ndarray       # log(1 + g/kg)
    lonlat: np.ndarray
    depth: np.ndarray
    site: np.ndarray    # location number
    cache: dict = field(default_factory=dict)  # graphs and embeddings, which hold no carbon

    @classmethod
    def from_table(cls, t: pd.DataFrame, y=None):
        lonlat = t[["longitude", "latitude"]].to_numpy(float)
        return cls(t[C.FEATURES].to_numpy(float), np.log1p(t[C.TARGET].to_numpy(float)) if y is None else y,
                   lonlat, t["depth"].to_numpy(), np.unique(lonlat, axis=0, return_inverse=True)[1].ravel())


# ---- Baselines -------------------------------------------------------------------------

def depth_mean(d, train, test, seed):
    means = pd.Series(d.y[train]).groupby(d.depth[train]).mean()
    return means[d.depth[test]].to_numpy()


def _by_depth(d, train, test, fn):
    out = np.empty(len(test))
    for depth in np.unique(d.depth[test]):
        a, m = train[d.depth[train] == depth], d.depth[test] == depth
        out[m] = fn(a, test[m])
    return out


def kriging(d, train, test, seed):
    rng = np.random.default_rng(seed)
    return _by_depth(d, train, test, lambda a, b: krige(d.lonlat[a], d.y[a], d.lonlat[b], rng)[0])


def forest(seed, **kw):
    return RandomForestRegressor(100, max_features=1 / 3, min_samples_leaf=2, random_state=seed, n_jobs=1, **kw)


def random_forest(d, train, test, seed):
    return forest(seed).fit(d.x[train], d.y[train]).predict(d.x[test])


def forest_kriging(d, train, test, seed):
    """Random Forest plus kriging of its out-of-bag residuals."""
    rf = forest(seed, oob_score=True).fit(d.x[train], d.y[train])
    resid = np.zeros(len(d.y))
    resid[train] = d.y[train] - rf.oob_prediction_
    rng = np.random.default_rng(seed)
    return rf.predict(d.x[test]) + _by_depth(d, train, test, lambda a, b: krige(d.lonlat[a], resid[a], d.lonlat[b], rng)[0])


def neighbour_table(d, train, k=C.K_NEIGHBOURS):
    """Carbon and distance of the k nearest training layers at other locations, for every row."""
    mask = np.zeros(len(d.y), bool)
    mask[train] = True
    src, dst, km = knn_edges(d.lonlat, d.depth, k, mask)
    order = np.lexsort((km, dst))
    src, dst, km = src[order], dst[order], km[order]
    rank = np.arange(len(dst)) - np.searchsorted(dst, dst)
    carbon, dist = np.full((len(d.y), k), np.nan), np.full((len(d.y), k), np.nan)
    carbon[dst, rank], dist[dst, rank] = d.y[src], km
    return carbon, dist


def forest_neighbours(d, train, test, seed):
    """Random Forest with neighbour carbon and distance as inputs (Sekulic et al., 2020)."""
    x = np.c_[d.x, np.hstack(neighbour_table(d, train))]
    return forest(seed).fit(x[train], d.y[train]).predict(x[test])


# ---- Neural networks -------------------------------------------------------------------

def adjacency(src, dst, n, kind, weight=None):
    """Sparse matrix that gathers messages: symmetric GCN normalisation, or a neighbour mean."""
    weight = np.ones(len(src)) if weight is None else weight
    a = sp.csr_matrix((weight, (dst, src)), (n, n))
    if kind == "gcn":
        a = a + sp.eye(n, format="csr")  # self loops
        d_in = 1 / np.sqrt(np.asarray(a.sum(1)).ravel())
        a = sp.diags(d_in) @ a @ sp.diags(d_in)
    else:
        a = sp.diags(1 / np.maximum(np.asarray(a.sum(1)).ravel(), 1e-12)) @ a
    a = a.tocsr()
    return torch.sparse_csr_tensor(torch.tensor(a.indptr, dtype=torch.long), torch.tensor(a.indices, dtype=torch.long),
                                   torch.tensor(a.data, dtype=torch.float), (n, n))


def gcn_layer(n_in, n_out):
    return GCNConv(n_in, n_out, normalize=False)  # adjacency() has already normalised


class Net(nn.Module):
    """Two hidden layers of 64. conv is 'none', 'gcn' or 'sage'."""

    def __init__(self, n_in, conv, hidden=64):
        super().__init__()
        make = {"none": nn.Linear, "gcn": gcn_layer,
                "sage": lambda a, b: SAGEConv(a, b, aggr="sum")}[conv]  # adjacency() rows sum to 1
        self.conv, self.a, self.b = conv, make(n_in, hidden), make(hidden, hidden)
        self.out = nn.Linear(hidden, 1)

    def hidden(self, x, adj):
        for layer in (self.a, self.b):
            x = layer(x) if self.conv == "none" else layer(x, adj)
            x = nn.functional.dropout(torch.relu(x), 0.1, self.training)
        return x

    def forward(self, x, adj):
        return self.out(self.hidden(x, adj)).squeeze(-1)


# name: (layer type, edges, coordinates as inputs, neighbour carbon as input)
DESIGNS = {
    "no_graph": ("none", None, None, False),
    "gcn_all_depths_raw_xy": ("gcn", "radius_all", "raw", False),
    "gcn_all_depths": ("gcn", "radius_all", None, False),
    "gcn_same_depth": ("gcn", "radius_depth", None, False),
    "gcn_knn": ("gcn", "knn", None, False),
    "sage_knn": ("sage", "knn", None, False),
    "sage_knn_carbon": ("sage", "knn", None, True),
}


def graph_for(d, conv, kind):
    if kind is None:
        return None
    if kind == "knn":
        src, dst, km = knn_edges(d.lonlat, d.depth, C.K_NEIGHBOURS)
        return adjacency(src, dst, len(d.y), conv, np.exp(-km / np.median(km)))
    src, dst, _ = radius_edges(d.lonlat, C.RADIUS_KM, d.depth if kind == "radius_depth" else None)
    return adjacency(src, dst, len(d.y), conv)


def carbon_inputs(d, known, scale):
    """Distance-weighted neighbour carbon, and log distance to the nearest neighbour.

    Only layers in `known` supply carbon, and a layer never sees carbon from its own location.
    """
    carbon, dist = neighbour_table(d, known)
    w = 1 / (dist + 1)
    mean = np.nansum(np.nan_to_num(carbon) * np.nan_to_num(w), 1) / np.maximum(np.nansum(w, 1), 1e-12)
    return np.c_[(mean - scale[0]) / scale[1], np.log1p(np.nan_to_num(dist[:, 0], nan=1e4)) / 5]


def standardise(x, fit):
    """Scale by the training rows, after limiting every covariate to its training range.

    A land cover that is almost absent from training has a standard deviation near zero, and
    a new area where it is common would otherwise get inputs of many thousands.
    """
    limited = np.clip(x, x[fit].min(0), x[fit].max(0))
    return (limited - x[fit].mean(0)) / (x[fit].std(0) + 1e-9)


def fit_network(design, epochs=300, patience=20, lr=0.01):
    """A function that trains the design and returns predictions and last hidden layer for every row."""
    conv, kind, xy, use_carbon = DESIGNS[design]

    def run(d, train, seed):
        torch.manual_seed(seed)
        # Early stopping uses 15 % of the training locations.
        fit, val = next(GroupShuffleSplit(1, test_size=0.15, random_state=seed).split(train, groups=d.site[train]))
        fit, val = train[fit], train[val]
        x = standardise(d.x, fit)
        if xy == "raw":
            x = np.c_[x, d.lonlat]
        scale = d.y[fit].mean(), d.y[fit].std()
        y = torch.tensor((d.y - scale[0]) / scale[1], dtype=torch.float)
        as_input = lambda known: torch.tensor(  # noqa: E731
            np.c_[x, carbon_inputs(d, known, scale)] if use_carbon else x, dtype=torch.float)
        x_fit = as_input(fit)
        if (conv, kind) not in d.cache:
            d.cache[conv, kind] = graph_for(d, conv, kind)
        adj = d.cache[conv, kind]
        net = Net(x_fit.shape[1], conv)
        opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=1e-4)
        best, state, wait = np.inf, None, 0
        for _ in range(epochs):
            net.train(), opt.zero_grad()
            nn.functional.mse_loss(net(x_fit, adj)[fit], y[fit]).backward()
            opt.step()
            net.eval()
            with torch.no_grad():
                loss = nn.functional.mse_loss(net(x_fit, adj)[val], y[val]).item()
            if loss < best - 1e-4:
                best, wait, state = loss, 0, {k: v.clone() for k, v in net.state_dict().items()}
            else:
                wait += 1
                if wait > patience:
                    break
        net.load_state_dict(state)
        net.eval()
        with torch.no_grad():
            hidden = net.hidden(as_input(train), adj)
            return net.out(hidden).squeeze(-1).numpy() * scale[1] + scale[0], hidden.numpy()

    return run


def network(design):
    return lambda d, train, test, seed: fit_network(design)(d, train, seed)[0][test]


def triplet_embeddings(d, seed, epochs=50):
    """Self-supervised GCN embeddings of the first design: neighbours close, random layers apart."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    x = torch.tensor(np.c_[(d.x - d.x.mean(0)) / (d.x.std(0) + 1e-9), d.lonlat], dtype=torch.float)
    src, dst, _ = radius_edges(d.lonlat, C.RADIUS_KM)
    adj = adjacency(src, dst, len(x), "gcn")
    first, second = gcn_layer(x.shape[1], 128), gcn_layer(128, 64)
    opt = torch.optim.Adam([*first.parameters(), *second.parameters()], lr=0.01)
    linked = np.unique(dst)
    order = np.argsort(dst, kind="stable")
    start, count = np.searchsorted(dst[order], linked), np.bincount(dst)[linked]
    embed = lambda: second(torch.relu(first(x, adj)), adj)  # noqa: E731
    for _ in range(epochs):
        opt.zero_grad()
        positive = src[order][start + (rng.random(len(linked)) * count).astype(int)]
        negative = rng.integers(0, len(x), len(linked))
        z = embed()
        nn.functional.triplet_margin_loss(z[linked], z[positive], z[negative]).backward()
        opt.step()
    with torch.no_grad():
        return embed().numpy()


def forest_embeddings(d, train, test, seed):
    """Random Forest with the self-supervised embeddings added to the covariates."""
    if seed not in d.cache:
        d.cache[seed] = triplet_embeddings(d, seed)
    x = np.c_[d.x, d.cache[seed]]
    return forest(seed).fit(x[train], d.y[train]).predict(x[test])


MODELS = {"depth_mean": depth_mean, "kriging": kriging, "random_forest": random_forest,
          "forest_kriging": forest_kriging, "forest_neighbours": forest_neighbours,
          "forest_embeddings": forest_embeddings, **{name: network(name) for name in DESIGNS}}
