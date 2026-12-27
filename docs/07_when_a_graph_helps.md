# Stage 7: when does a graph help?

`scripts/06_when_graphs_help.py` changes one condition at a time. All runs hold out whole locations.

**Density.** The USA has far more profiles than the other countries. The script draws random subsets of 1,000 to 16,000
profiles and also uses all of them, so that only the density changes. Subsets of up to 8,000 are drawn three times.
Output: `results/06_density.csv`.

**Simulation.** Locations and covariates are those of 2,000 random Mexican profiles. The target is simulated:

    y = sqrt(0.4) * trend + sqrt(s) * field + sqrt(0.6 - s) * noise

`trend` is a Random Forest fitted to the real log carbon, so it depends on the covariates in a realistic way. `field` is
a Gaussian field with correlation exp(-distance / range), shared by the depths of a profile. `noise` is independent for
each layer. The spatial share `s` is 0, 0.2 or 0.4 and the range is 5, 20, 100 or 300 km, with three draws each. These
targets are not soil measurements. Output: `results/06_simulation.csv`.

**Neighbour residual correlation.** This is a check that can be made before a graph network is built:

1. Predict each layer with a Random Forest that has not seen its location.
2. Take the residuals.
3. Correlate each residual with the mean residual of the 8 nearest layers of the same depth.

A value near zero means that neighbours know little that the covariates have missed, so little is expected from a graph.
Whether the value does predict the gain is part of the test. It is computed for every country (`results/06_neighbour_check.csv`), density and simulation, and compared with the
gain a graph network brings over the same network without a graph.

One small file per run is kept in `data/stage7/`. Delete that folder to compute them again.

The forest scores of the simulated runs depend slightly on the number of threads used for linear algebra, by up to 0.004
in the run that was checked. The saved rows come from the default of 7 workers with one thread each. With `--workers 1`,
set `OMP_NUM_THREADS=1` to get the same values.
