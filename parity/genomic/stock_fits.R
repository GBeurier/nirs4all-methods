# Stock fits shared by the standalone checks and the CLI. No native package needed.
mixed_lmer_control <- function() lme4::lmerControl(optimizer = "bobyqa", optCtrl = list(rhoend = 1e-10))
mixed_sommer_control <- function() sommer::mmes_control(formulation = "henderson",
  convergence = list(maxIters = 100, likelihoodTol = 1e-11, parameterTol = 1e-10),
  diagnostics = list(verbose = FALSE, dateWarning = FALSE))

mixed_lme <- function(fixed, grouping, d, reml) {
  nlme::lme(fixed, random = grouping, data = d, method = if (reml) "REML" else "ML",
                   control = nlme::lmeControl(tolerance = 1e-10, msTol = 1e-12, opt = "optim", niterEM = 200))
}

hybrid_control <- function() sommer::mmes_control(formulation = "henderson",
  convergence = list(maxIters = 150, likelihoodTol = 1e-12, parameterTol = 1e-11),
  diagnostics = list(verbose = FALSE, dateWarning = FALSE))

# Independent square root of a parental Gram matrix.
parent_root <- function(M) {
  p <- colMeans(M)/2
  z <- scale(M, scale=FALSE)/sqrt(2*sum(p*(1-p)))
  e <- eigen(tcrossprod(z), symmetric=TRUE)
  keep <- e$values > 1e-10
  sweep(e$vectors[,keep], 2, sqrt(e$values[keep]), "*")
}

# One effect per parent, one per unordered cross and one per parent for the
# difference between its use as mother and as father.
diallel_design <- function(M, h) {
  r <- parent_root(M)
  a <- r[h$i,]
  b <- r[h$j,]
  pair <- function(i) {
    o <- outer(a[i,], b[i,])
    as.vector(o + t(o)) / sqrt(2)
  }
  list(general = a + b, reciprocal = a - b,
       specific = t(vapply(seq_len(nrow(h)), pair, numeric(ncol(r)^2))))
}

parent_design <- function(A, B, h) {
  m <- parent_root(A)[h$i,]
  f <- parent_root(B)[h$j,]
  s <- t(vapply(seq_len(nrow(h)), function(i) as.vector(outer(m[i,], f[i,])), numeric(ncol(m)*ncol(f))))
  list(m = m, f = f, s = s)
}

# Two or three kernels, given as independent square roots.
hybrid_stock <- function(h, m, f, s, test, sc) {
  query <- cbind(m,f,s)[test,]
  dat <- data.frame(y=h$y[!test])
  rownames(dat) <- seq_len(nrow(dat))
  terms <- lapply(Filter(Negate(is.null), list(a = m, b = f, c = s)), function(z) z[!test,])
  for (k in names(terms))
    dimnames(terms[[k]]) <- list(rownames(dat), paste0(k, seq_len(ncol(terms[[k]]))))
  list2env(terms, environment())
  random <- reformulate(sprintf("vsm(ism(%s))", names(terms)))
  ref <- mmes(y ~ 1, random = random, data = dat, control = sc)
  list(variance = as.numeric(unlist(ref$theta)), mean = drop(drop(ref$b) + query %*% ref$u))
}

# Replicates allow an independent within-cell estimate of the residual.
# For a balanced network with an interior optimum, GLS on the means fits
# G + I * residual / replicates. Remove that known sampling term afterwards.
structured_stock <- function(dat, random, reml = TRUE) {
  if (startsWith(random, "str")) {
    fit <- lme4::lmer(y ~ x + (1 + x | g), dat, REML = reml, control = mixed_lmer_control())
    g <- as.matrix(lme4::VarCorr(fit)$g)
    return(list(variance = c(g[1, 1], g[2, 1], g[2, 2], sigma(fit)^2),
                mean = unname(fitted(fit)), likelihood_per_df = as.numeric(logLik(fit)) / (nrow(dat) - 2)))
  }
  if (startsWith(random, "cor")) {
    cells <- interaction(dat$trial, dat$g)
    reps <- unique(as.numeric(table(cells)))
    stopifnot(length(reps) == 1, reps > 1)
    e <- sum((dat$y - ave(dat$y, cells))^2) / (nrow(dat) - nlevels(cells))
    means <- aggregate(y ~ trial + g, dat, mean)
    means <- means[order(means$g, means$trial), ]
    means$i <- as.integer(means$trial)
    homogeneous <- startsWith(random, "corv")
    # Empirical moments give feasible starts for the general correlation.
    wide <- xtabs(y ~ g + trial, means)
    init <- cor(wide)
    corr <- if (homogeneous) nlme::corCompSymm(form = ~ 1 | g) else
      nlme::corSymm(init[lower.tri(init)], form = ~ i | g)
    weights <- if (!homogeneous) {
      scales <- apply(wide, 2, sd)
      nlme::varIdent(scales[-1] / scales[1], form = ~ 1 | trial)
    }
    fit <- nlme::gls(y ~ trial, means, correlation = corr, weights = weights,
                     control = nlme::glsControl(tolerance = 1e-11, msTol = 1e-12))
    g <- as.matrix(nlme::getVarCov(fit, individual = 1))
    diag(g) <- diag(g) - e / reps
    stopifnot(min(eigen(g, symmetric = TRUE)$values) > 0)
    r <- cov2cor(g)
    v <- if (homogeneous) c(r[2, 1], g[1, 1]) else c(r[upper.tri(r)], diag(g))
    return(list(variance = c(v, e)))
  }
  diagonal <- startsWith(random, "diag")
  fit <- if (diagonal) {
    mmes(y ~ trial, random = ~ vsm(dsm(trial), ism(g)), data = dat, control = mixed_sommer_control())
  } else {
    mmes(y ~ trial, random = ~ vsm(usm(trial), ism(g)), data = dat, control = mixed_sommer_control())
  }
  g <- fit$theta[[1]]
  v <- if (diagonal) diag(g) else g[upper.tri(g, diag = TRUE)]
  list(variance = c(v, fit$theta[[2]]))
}
