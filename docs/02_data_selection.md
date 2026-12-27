# Stage 2: data selection

`scripts/01_select_profiles.py` reads WoSIS and keeps layers that have organic carbon, clay, sand, silt and pH in
water. The rules below are applied in order. `results/01_selection_log.csv` gives the number of layers and profiles
left after each one.

| Rule | Reason |
|---|---|
| not an organic surface layer | the target is mineral soil |
| lower depth is below upper depth, and the layer starts above 30 cm | needed for the 0-30 cm layers |
| location known to 1 km or better | the covariates are read at the location |
| clay + sand + silt between 90 and 110 % | removes entry errors |
| organic carbon 0-580 g/kg and pH 2-12 | 580 g/kg is the carbon content of pure organic matter with the 1.724 factor |
| not a copy of another profile | see below |
| not on a placeholder coordinate | see below |
| country has at least 500 profiles left | enough data for five folds |

**Copies.** WoSIS combines many source databases, and some profiles were contributed by more than one of them. In
Benin, for example, profiles 1492666 and 1513287 have the same coordinates, depths and values but come from the
databases `WD-WISE` and `AF-AfSP`. A copy can sit in the training data while the original is being predicted. Two
profiles count as copies when their depths match, their values match to one decimal and they are within 10 km. The one
with the lower identifier is kept.

**Placeholder coordinates.** One point in Columbia, Missouri carries 1,473 profiles, which cannot be where they were
all dug. Points (to 0.001 degree) with more than 10 profiles are dropped. There are 12 of them, with 1,748 profiles, and
all are in the USA.

Both rules, and the country minimum of 500, were set before any model was trained. An earlier minimum of 1,000
profiles was lowered when the removal of copies had shrunk several countries.
