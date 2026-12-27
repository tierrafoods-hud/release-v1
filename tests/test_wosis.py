"""Checks on the rules for duplicate profiles and placeholder coordinates."""
import pandas as pd

from soilgraph import config as C
from soilgraph.wosis import duplicate_profiles, placeholder_profiles


def layer(pid, lon, orgc):
    return dict(profile_id=pid, longitude=lon, latitude=0.0, upper_depth=0, lower_depth=20,
                orgc=orgc, clay=20, sand=50, silt=30, phaq=6)


def test_copy_nearby_is_dropped_but_not_far_away():
    t = pd.DataFrame([layer(1, 0, 5), layer(2, 0.01, 5), layer(3, 5, 5), layer(4, 0, 6)])
    assert duplicate_profiles(t) == {2}


def test_crowded_point_is_dropped():
    t = pd.DataFrame([layer(i, 1.0, i) for i in range(C.MAX_PER_POINT + 1)] + [layer(99, 2.0, 1)])
    assert placeholder_profiles(t) == set(range(C.MAX_PER_POINT + 1))
