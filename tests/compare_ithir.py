"""Compare the Python spline with the R package ithir on 300 random profiles.

Optional: needs R with ithir. Usage: python tests/compare_ithir.py <path to Rscript>
"""
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from soilgraph import config as C
from soilgraph import spline

d = pd.read_parquet(C.DATA / "selected_layers.parquet").sort_values(["profile_id", "upper_depth"])
overlap = d["upper_depth"] < d.groupby("profile_id")["lower_depth"].shift()
size = d.groupby("profile_id")["orgc"].transform("size")
deep = d.groupby("profile_id")["lower_depth"].transform("max") >= 30
top = d.groupby("profile_id")["upper_depth"].transform("min") == 0
ok = d[(size > 1) & deep & top & ~d["profile_id"].isin(d.loc[overlap, "profile_id"])]
ids = np.random.default_rng(C.SEED).choice(ok["profile_id"].unique(), 300, replace=False)
ok = ok[ok["profile_id"].isin(ids)]
with tempfile.TemporaryDirectory() as tmp:
    src, dst = Path(tmp) / "in.csv", Path(tmp) / "out.csv"
    ok[["profile_id", "upper_depth", "lower_depth", "orgc"]].to_csv(src, index=False)
    subprocess.run([sys.argv[1], str(Path(__file__).with_suffix(".R")), str(src), str(dst)], check=True)
    r = pd.read_csv(dst).set_index("id" if "id" in pd.read_csv(dst, nrows=0) else "profile_id")
diff, gaps = [], []
for pid, p in ok.groupby("profile_id"):
    u, l = p["upper_depth"].to_numpy(float), p["lower_depth"].to_numpy(float)
    coef = spline.fit(u, l, p["orgc"], C.SPLINE_LAMBDA)
    mine = [max(spline.interval_mean(u, l, coef, a, b)[0], 0) for a, b in C.DEPTHS]
    gaps.append((u[1:] > l[:-1]).any())
    diff.append(np.abs(np.array(mine) - r.loc[pid].iloc[:3].to_numpy(float)))
diff, gaps = np.array(diff), np.array(gaps)
# ithir interpolates across unsampled gaps and averages whole-centimetre points.
for name, part in (("no gaps between layers", diff[~gaps]), ("with gaps", diff[gaps])):
    print(f"{name}: {len(part)} profiles, absolute difference in g/kg: median {np.nanmedian(part):.4f}, "
          f"95th percentile {np.nanpercentile(part, 95):.4f}, largest {np.nanmax(part):.4f}")
