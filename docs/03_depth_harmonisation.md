# Stage 3: depth harmonisation

`scripts/02_harmonise_depths.py` fits the equal-area quadratic spline of Bishop et al. (1999) to each profile and
property, with a smoothing parameter of 0.1, and averages it over 0-5, 5-15 and 15-30 cm. The code is in
`src/soilgraph/spline.py`.

- A standard layer is kept only when the profile was sampled over at least half of it.
- The average uses the sampled part of the layer. The spline is not extended below the deepest sample or read across
  unsampled gaps.
- Results are limited to the range of the values sampled in that profile, because splines can overshoot.
- Profiles whose layers overlap cannot be fitted and are skipped.

## Check against `ithir`

The R package `ithir` has the same spline. `tests/compare_ithir.py` fits 300 random profiles with both. For the 298
profiles without gaps between layers the median difference was 0.06 g/kg, the 95th percentile 0.75 g/kg and the largest
7.8 g/kg. `ithir` averages the curve at whole centimetres, while this code integrates it exactly, so the results differ
more where carbon falls steeply with depth.

Gaps make a larger difference, because `ithir` also averages the curve across them. In profile 1495463, which was
sampled at 0-6, 12-16 and 16-33 cm, the 5-15 cm layer would have 126 g/kg here and has 168 g/kg in `ithir`. The release
drops this layer, because less than half of it was sampled.
