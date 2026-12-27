# Fits the same profiles with ithir, for tests/compare_ithir.py.
args <- commandArgs(trailingOnly = TRUE)
suppressMessages(library(ithir))
d <- read.csv(args[1])
fit <- ea_spline(d, var.name = "orgc", lam = 0.1, d = t(c(0, 5, 15, 30)), vlow = 0, show.progress = FALSE)
write.csv(fit$harmonised, args[2], row.names = FALSE)
