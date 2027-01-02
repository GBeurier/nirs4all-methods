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

parent_design <- function(A, B, h) {
  # Independent square roots of the two parental Gram matrices.
  root <- function(M) {
    p <- colMeans(M)/2
    z <- scale(M, scale=FALSE)/sqrt(2*sum(p*(1-p)))
    e <- eigen(tcrossprod(z), symmetric=TRUE)
    keep <- e$values > 1e-10
    sweep(e$vectors[,keep], 2, sqrt(e$values[keep]), "*")
  }
  m <- root(A)[h$i,]
  f <- root(B)[h$j,]
  s <- t(vapply(seq_len(nrow(h)), function(i) as.vector(outer(m[i,], f[i,])), numeric(ncol(m)*ncol(f))))
  list(m = m, f = f, s = s)
}

hybrid_stock <- function(h, m, f, s, test, sc) {
  query <- cbind(m,f,s)[test,]
  dat <- data.frame(y=h$y[!test])
  m <- m[!test,]
  f <- f[!test,]
  s <- s[!test,]
  rownames(m) <- rownames(f) <- rownames(s) <- rownames(dat)
  colnames(m) <- paste0("a",seq_len(ncol(m)))
  colnames(f) <- paste0("b",seq_len(ncol(f)))
  colnames(s) <- paste0("c",seq_len(ncol(s)))
  ref <- mmes(y ~ 1, random = ~ vsm(ism(m)) + vsm(ism(f)) + vsm(ism(s)), data = dat, control = sc)
  list(variance = as.numeric(unlist(ref$theta)), mean = drop(drop(ref$b) + query %*% ref$u))
}
