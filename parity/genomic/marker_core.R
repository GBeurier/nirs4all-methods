# Synthetic marker references. Run with the private library first on R_LIBS.
options(digits = 16)
for (pkg in c("rrBLUP", "AGHmatrix", "gaston", "sommer")) {
  stopifnot(requireNamespace(pkg, quietly = TRUE))
  cat(pkg, as.character(packageVersion(pkg)), packageDescription(pkg)$License, "\n")
}
x <- matrix(c(
  0, 0, 1, 0,
  0, 1, 2, 1,
  1, 0, 1, 1,
  1, 1, 0, 2,
  2, 1, 0, 1,
  2, 2, 2, 0,
  1, 0, 1, 2,
  0, 2, 0, 1,
  1, 1, 2, 1,
  2, 2, 2, 0
), ncol = 4, byrow = TRUE, dimnames = list(letters[1:10], LETTERS[1:4]))
d <- AGHmatrix::Gmatrix(x, method = "Vitezica")
print(d[1, ])
x[2, 4] <- NA
a <- rrBLUP::A.mat(x - 1, impute.method = "mean")
print(a[1, ])
print(rrBLUP::A.mat(x[, 1:2] - 1)[1, ])
suppressPackageStartupMessages(library(gaston))
b <- as.bed.matrix(x)
b@snps$chr <- rep(1L, 4)
b <- set.stats(b)
b <- set.hwe(b, method = "exact")
print(b@snps)
print(LD(b, lim = c(1, 3)))
z <- scale(x, center = TRUE, scale = FALSE)
z[is.na(z)] <- 0
freq <- colMeans(x, na.rm = TRUE) / 2
den <- sum(2 * freq * (1 - freq))
stopifnot(max(abs(a - tcrossprod(z) / den)) < 1e-9)
g <- exp(-as.matrix(dist(z))^2 / den)
ids <- rep(1:10, each = 3)
y <- rep(c(1, 2, 5, 1, 4, 6, 3, 0, 2, 5), each = 3) +
  rep(c(-0.7, 0.1, 0.6), 10)
inc <- diag(10)[ids, ]
for (k in list(NULL, a, g)) {
  fit <- if (is.null(k)) {
    rrBLUP::mixed.solve(y, Z = z[ids, ])
  } else {
    rrBLUP::mixed.solve(y, Z = inc, K = k)
  }
  print(c(fit$Vu, fit$Ve, fit$beta, fit$LL, fit$u))
}
# Match the full REML determinant convention on the singular kernels.
# Compare the exact likelihood at both optima in the same units.
single <- list()
for (k in list(a, g)) {
  ll <- function(r, show = FALSE) {
    v <- diag(30) + r * k[ids, ids]
    j <- solve(v)
    beta <- sum(j %*% y) / sum(j)
    e <- drop(crossprod(y - beta, j %*% (y - beta))) / 29
    value <- -0.5 * (29 * (1 + log(2 * pi * e)) +
      as.numeric(determinant(v)$modulus) + log(sum(j)))
    if (show) {
      print(c(value, beta, r * e, e, r * k[, ids] %*% j %*% (y - beta)))
      return(c(r * e, e))
    }
    value
  }
  optimum <- optimize(ll, c(0, 100), maximum = TRUE, tol = 1e-10)
  single[[length(single) + 1]] <- ll(optimum$maximum, TRUE)
  oracle <- rrBLUP::mixed.solve(y, Z = inc, K = k)
  stopifnot(abs(ll(oracle$Vu / oracle$Ve) - optimum$objective) < 29e-7)
}
# Separate pools. One of the 16 combinations is unobserved.
i <- rep(0:14, each = 3)
dam <- i %/% 4
sire <- i %% 4
hybrids <- data.frame(
  dam = factor(dam), sire = factor(sire), pair = factor(i),
  y = 2 * dam - 1.5 * sire + (-1)^(dam + sire) + rep(c(-0.7, 0.1, 0.6), 15)
)
# Independent plot-level REML for interior fits with an intercept.
dense <- function(y, kernels) {
  n <- length(y)
  blocks <- c(kernels, list(diag(n)))
  evaluate <- function(log_variance, gradient = FALSE, show = FALSE) {
    variance <- exp(log_variance)
    v <- Reduce("+", Map("*", variance, blocks))
    j <- solve(v)
    w <- rowSums(j)
    beta <- sum(w * y) / sum(w)
    p <- j - tcrossprod(w) / sum(w)
    z <- p %*% y
    if (gradient) {
      return(variance * vapply(blocks, function(k) {
        (sum(p * k) - drop(crossprod(z, k %*% z))) / 2
      }, numeric(1)))
    }
    value <- ((n - 1) * log(2 * pi) + as.numeric(determinant(v)$modulus) +
      log(sum(w)) + sum(y * z)) / 2
    if (show) print(c(variance, beta, -value))
    value
  }
  theta <- optim(rep(0, length(blocks)), evaluate,
                 gr = function(x) evaluate(x, TRUE), method = "BFGS",
                 control = list(reltol = 1e-14, maxit = 500))
  stopifnot(theta$convergence == 0)
  evaluate(theta$par, show = TRUE)
  exp(theta$par)
}
two_dense <- dense(y, list(a[ids, ids], g[ids, ids]))
hybrid_dense <- dense(hybrids$y, lapply(list(dam, sire, i), function(group) {
  1 * outer(group, group, "==")
}))
suppressPackageStartupMessages(library(sommer))
control <- mmes_control(
  formulation = "henderson",
  convergence = list(maxIters = 100, likelihoodTol = 1e-11, parameterTol = 1e-10),
  diagnostics = list(verbose = FALSE, dateWarning = FALSE)
)
# Factor both PSD kernels. No precision inverse or diagonal adjustment.
eig <- eigen(g, symmetric = TRUE)
keep <- eig$values > 10 * .Machine$double.eps * eig$values[1]
basis <- sweep(eig$vectors[, keep], 2, sqrt(eig$values[keep]), "*")
colnames(basis) <- paste0("g", seq_len(ncol(basis)))
stopifnot(max(abs(g - tcrossprod(basis))) < 1e-12)
dat <- data.frame(y)
add <- z[ids, ] / sqrt(den)
rbf <- basis[ids, ]
rownames(add) <- rownames(rbf) <- rownames(dat)
two <- mmes(y ~ 1, random = ~ vsm(ism(add)) + vsm(ism(rbf)),
            data = dat, control = control)
print(two$theta)
print(two$b)
print(two$u)
hybrid <- mmes(y ~ 1, random = ~ dam + sire + pair,
               data = hybrids, control = control)
print(hybrid$theta)
print(hybrid$b)
print(hybrid$u)
print(c("unseen cross" = drop(hybrid$b) + hybrid$u[4, 1] + hybrid$u[8, 1]))
close <- function(x, reference) {
  stopifnot(length(x) == length(reference),
            all(abs(x - reference) <= 1e-5 * pmax(1, abs(reference))))
}
close(unlist(two$theta), two_dense)
close(unlist(hybrid$theta), hybrid_dense)
# A tenfold column scale moves the variance ratio away from zero in
# rrBLUP's scalar search. Undo that change for both Vu and the BLUPs.
for (j in 1:2) {
  design <- list(add, rbf)[[j]]
  fit <- rrBLUP::mixed.solve(y, Z = 10 * design)
  close(c(100 * fit$Vu, fit$Ve), single[[j]])
  print(c(100 * fit$Vu, fit$Ve, fit$beta, (10 * design %*% fit$u)[seq(1, 30, 3)]))
}
