# Separate process, results only. The caller supplies complete diploid panels.
args <- commandArgs(trailingOnly = TRUE)
request <- jsonlite::read_json(args[1], simplifyVector = TRUE)
options(digits = 17)
pin <- function(package, version) {
  stopifnot(as.character(packageVersion(package)) == version,
            packageDescription(package)$License == "GPL-3")
}
x <- request$x
p <- request$params
n <- nrow(x)
m <- ncol(x)
dimnames(x) <- list(paste0("g", seq_len(n)), paste0("m", seq_len(m)))

support <- function() {
  pin("gaston", "1.6")
  suppressPackageStartupMessages(library(gaston))
  bed <- as.bed.matrix(x)
  bed@snps$chr <- rep(1L, m)
  bed <- set.stats(bed)
  if (request$name == "marker_qc") {
    stats <- set.hwe(bed, method = "exact")@snps
    variable <- apply(x, 2, var) > 0
    return(which(variable & stats$maf >= p$min_maf &
                 stats$callrate >= 1 - p$max_missing & stats$hwe >= p$min_hwe) - 1L)
  }
  # gaston returns squared correlations. Apply the declared keep-first rule.
  r2 <- LD(bed, lim = c(1, m))
  chr <- request$feature_groups
  kept <- integer()
  for (j in seq_len(m)) {
    prior <- kept[chr[kept] == chr[j] & j - kept < p$window_size]
    if (!any(r2[j, prior] > p$threshold)) kept <- c(kept, j)
  }
  kept - 1L
}

# One factor in the training eigenspace and its held-out extension.
factor_rows <- function(k, cross) {
  eig <- eigen(k, symmetric = TRUE)
  keep <- eig$values > n * .Machine$double.eps * eig$values[1]
  v <- eig$vectors[, keep, drop = FALSE]
  s <- sqrt(eig$values[keep])
  rbind(sweep(v, 2, s, "*"), sweep(cross %*% v, 2, s, "/"))
}
predict_panel <- function() {
  pin("rrBLUP", "4.6.3")
  query <- request$query
  y <- request$y
  train <- seq_len(n)
  test <- n + seq_len(nrow(query))
  # Match likelihood constants in plot space, using the stock fit's
  # intercept and variance estimates, independently of the Methods solver.
  answer <- function(prediction, intercept, variance, factors) {
    if (!isTRUE(request$diagnostics)) return(prediction)
    covariance <- diag(tail(variance, 1), n)
    for (j in seq_along(factors)) {
      covariance <- covariance + variance[j] * tcrossprod(factors[[j]])
    }
    residual <- y - as.numeric(intercept)
    ld <- as.numeric(determinant(covariance, logarithm = TRUE)$modulus)
    if (p$reml) ld <- ld + log(sum(solve(covariance, rep(1, n))))
    ll <- -0.5 * ((n - p$reml) * log(2 * pi) + ld +
                  sum(residual * solve(covariance, residual)))
    c(prediction, variance, ll)
  }
  f <- colMeans(x) / 2
  v <- 2 * f * (1 - f)
  z <- sweep(rbind(x, query), 2, 2 * f)
  add <- z / sqrt(sum(v))
  stopifnot(max(abs(rrBLUP::A.mat(x - 1) - tcrossprod(add[train, ]))) < 1e-10)
  if (request$name == "rkhs") {
    k <- exp(-p$gamma * as.matrix(dist(add))^2)
    design <- factor_rows(k[train, train], k[test, train])
  } else if (p$relationship == "standardized") {
    design <- sweep(z, 2, sqrt(m * v), "/")
  } else if (p$relationship == "additive_dominance") {
    pin("AGHmatrix", "3.0.3")
    pin("sommer", "4.5.32")
    suppressPackageStartupMessages(library(sommer))
    d <- AGHmatrix::Gmatrix(x, method = "Vitezica")
    code <- function(row) ifelse(row == 0, -2 * f^2,
                            ifelse(row == 1, v, -2 * (1 - f)^2))
    dom <- t(apply(rbind(x, query), 1, code)) / sqrt(sum(v^2))
    stopifnot(max(abs(d - tcrossprod(dom[train, ]))) < 1e-9)
    dom <- factor_rows(d, tcrossprod(dom[test, ], dom[train, ]))
    dat <- data.frame(y)
    a <- add[train, ]
    b <- dom[train, ]
    rownames(a) <- rownames(b) <- rownames(dat)
    colnames(b) <- paste0("d", seq_len(ncol(b)))
    control <- mmes_control(formulation = "henderson",
      convergence = list(maxIters = 100, likelihoodTol = 1e-11, parameterTol = 1e-10),
      diagnostics = list(verbose = FALSE, dateWarning = FALSE))
    fit <- mmes(y ~ 1, random = ~ vsm(ism(a)) + vsm(ism(b)), data = dat, control = control)
    prediction <- drop(fit$b) + drop(cbind(add[test, ], dom[test, ]) %*% fit$u)
    return(answer(prediction, fit$b, unlist(fit$theta), list(a, b)))
  } else {
    design <- add
  }
  # Scale both factors to move the variance ratio away from the lower
  # end of mixed.solve's scalar search. The corresponding BLUP rescales.
  design <- 10 * design
  fit <- rrBLUP::mixed.solve(y, Z = design[train, ], method = if (p$reml) "REML" else "ML")
  prediction <- drop(fit$beta) + drop(design[test, ] %*% fit$u)
  answer(prediction, fit$beta, c(100 * fit$Vu, fit$Ve), list(design[train, ] / 10))
}

values <- if (is.null(request$y)) support() else predict_panel()
writeLines(sprintf("%.17g", values), args[2])
