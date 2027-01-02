# Synthetic REML references for test_approximate_core.cpp. The factored
# design preserves null directions and sets the kernel's variance units.
options(digits = 16)
print(packageVersion("rrBLUP"))
m <- outer(0:11, 0:4, function(i, j) ((i * (j + 1) + i %/% (j + 2)) %% 3))
p <- colMeans(m) / 2
z <- sweep(m, 2, 2 * p)
id <- rep(1:12, each = 3)
y <- 2 + z[id, 1] + z[id, 2] / 2 - z[id, 5] + rep(c(-0.7, 0.1, 0.6), 12)
for (f in list(z / sqrt(sum(2 * p * (1 - p))),
               sweep(z, 2, sqrt(10 * p * (1 - p)), "/"))) {
  design <- f[id, ]
  # Scaling Z changes the absolute ratio tolerance in mixed.solve.
  # Return to the original units and compare the profile maximum below.
  fit <- rrBLUP::mixed.solve(y, Z = 10 * design)
  fit$Vu <- 100 * fit$Vu
  v <- fit$Vu * tcrossprod(design) + diag(fit$Ve, length(y))
  j <- solve(v)
  ll <- -0.5 * (35 * log(2 * pi) + as.numeric(determinant(v)$modulus) +
    log(sum(j)) + drop(crossprod(y - 2, j %*% (y - 2))))
  print(c(fit$Vu, fit$Ve, fit$beta, ll))
  profile <- function(ratio, report = FALSE) {
    v <- diag(36) + ratio * tcrossprod(design)
    j <- solve(v)
    e <- drop(crossprod(y - 2, j %*% (y - 2))) / 35
    value <- -0.5 * (35 * (1 + log(2 * pi * e)) + log(sum(j)) +
      as.numeric(determinant(v)$modulus))
    if (report) print(c(ratio * e, e, value))
    value
  }
  sol <- optimize(profile, c(0, 10), maximum = TRUE, tol = 1e-10)
  stopifnot(abs(profile(sol$maximum, TRUE) - ll) < 35e-7)
}
