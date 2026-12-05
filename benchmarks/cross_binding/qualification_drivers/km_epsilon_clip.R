# The named Methods adapter `epsilon_clip` of the Kubelka-Munk forward, shared by the R SDK driver and the CLI script.
#
# The n4m Kubelka-Munk forward divides a percent matrix by 100 and clamps the reflectance fraction to
# [epsilon, 1 - epsilon] before (1 - R)^2 / (2 R). That clamp declares the physical domain of the observed formula;
# mdatools::prep.ref2km has no form for it. The adapter is that one precondition and nothing else: it divides by the
# declared scale and clips, then hands the fraction to the stock callable, which stays untouched. Where it clips
# nothing, the stock callable receives exactly the reflectance fraction.
#
# Both modes source this very file, so the function body (and its digest) is one.
epsilon_clip <- function(X, scale, epsilon) {
  reflectance <- X / scale
  below <- reflectance < epsilon
  above <- reflectance > 1 - epsilon
  reflectance[below] <- epsilon
  reflectance[above] <- 1 - epsilon
  list(value = reflectance, mask = below | above, below = sum(below), above = sum(above))
}
