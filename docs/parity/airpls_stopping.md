# AirPLS numerical stopping

The 4 December 2026 analysis of Methods 1.6.0 compared a held-out
spectrum in `pls-normal-tall-v1` with pybaselines 1.2.1. The settings
were second differences, unnormalized weights, `lam=4000`, `max_iter=50`
and `tol=0.001`.

On that spectrum, iteration four has two remaining positive weights. The exact
minimizer is the line through those two active points. Their residuals are zero,
and only one other residual is negative. The stopping rule returns this solution.
Floating-point solves can assign either sign to the two near-zero residuals.
The observed pybaselines solve treats both as negative and runs another update.

With two distinct active channels, this line makes both the weighted
residual sum of squares and the second-difference penalty zero. Both
terms are nonnegative, so the line minimizes the objective. The stopping
decision depends on the signs of residuals at the active channels.

High-precision arithmetic confirmed this reading of the iteration.

See the [AirPLS method page](../methods/pp_airpls.md) for the operator and its comparison table.
