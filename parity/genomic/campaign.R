# One stock call on the same labelled inputs that the Python role received.
source(file.path(dirname(sub("^--file=", "", grep("^--file=", commandArgs(), value = TRUE)[1])),
                 "stock_fits.R"))
args <- commandArgs(trailingOnly = TRUE)
pkg <- sub("aghmatrix", "AGHmatrix", strsplit(args[1], "-")[[1]][2])
stopifnot(packageDescription(pkg)$Version == args[2])
suppressPackageStartupMessages(library(pkg, character.only = TRUE))
request <- jsonlite::fromJSON(file("stdin"))
d <- request$inputs
q <- request$query

mixed <- function() {
  dat <- data.frame(y = d$y, block = factor(d$factors$block),
                    treatment = factor(d$factors$treatment))
  if (pkg == "sommer") {
    fit <- mmes(y ~ treatment, random = ~block, data = dat, control = mixed_sommer_control())
    return(list(variance = as.numeric(unlist(fit$theta))))
  }
  if (pkg == "lme4") {
    fit <- lmer(y ~ treatment + (1 | block), dat, REML = TRUE, control = mixed_lmer_control())
    variance <- c(VarCorr(fit)$block[1], sigma(fit)^2)
  } else {
    fit <- mixed_lme(y ~ treatment, ~1 | block, dat, TRUE)
    # VarCorr.lme rounds to display precision.
    variance <- c(as.numeric(nlme::getVarCov(fit)), sigma(fit)^2)
  }
  grid <- model.matrix(~treatment, dat[!duplicated(dat$treatment), ])
  list(variance = variance, mean = drop(grid %*% fixef(fit)),
       std_error = sqrt(diag(grid %*% as.matrix(vcov(fit)) %*% t(grid))),
       likelihood_per_df = as.numeric(logLik(fit)) / (nrow(dat) - ncol(grid)))
}

field <- function() {
  dat <- data.frame(y = d$y, x = d$data$x, column = factor(d$data$column),
                    row = as.numeric(d$data$row))
  # corCAR1 keeps the distance across missing rows.
  fit <- gls(y ~ x, dat, correlation = corCAR1(.5, ~ row | column),
             control = glsControl(tolerance = 1e-11, msTol = 1e-12))
  phi <- as.numeric(coef(fit$modelStruct$corStruct, unconstrained = FALSE))
  plots <- model.matrix(~x, dat)
  list(variance = c(sigma(fit)^2, phi), mean = drop(plots %*% coef(fit)),
       std_error = sqrt(rowSums((plots %*% vcov(fit)) * plots)),
       likelihood_per_df = as.numeric(logLik(fit)) / (nrow(dat) - 2))
}

spline <- function() {
  # The cubic regression spline of mgcv penalises the integral of the squared bend.
  dat <- data.frame(y = d$y, x = d$data$x)
  knots <- sort(unique(dat$x))
  fit <- mgcv::gam(y ~ s(x, bs = "cr", k = length(knots)), data = dat, knots = list(x = knots),
                   method = "REML", control = mgcv::gam.control(epsilon = 1e-10, scalePenalty = FALSE,
                                                               newton = list(conv.tol = 1e-9)))
  at <- predict(fit, data.frame(x = request$query$data$x), se.fit = TRUE)
  list(variance = c(fit$sig2 / fit$sp[[1]], fit$sig2), mean = as.numeric(at$fit),
       std_error = as.numeric(at$se.fit))
}

animal <- function() {
  ids <- d$precisions$A[[1]]
  v <- d$precisions$A[[2]]
  P <- Matrix::sparseMatrix(v[, 1] + 1, v[, 2] + 1, x = v[, 3], symmetric = TRUE,
                            dims = rep(length(ids), 2), dimnames = list(ids, ids))
  P <- as(P, "generalMatrix")
  attr(P, "inverse") <- TRUE
  dat <- data.frame(y = d$y, x = d$data$x, pen = factor(d$data$pen),
                    animal = factor(d$data$animal, levels = ids))
  fit <- quietly(mmes(y ~ x, random = ~vsm(ism(animal), Gu = P) + pen, data = dat,
                      control = mixed_sommer_control()))
  list(variance = as.numeric(unlist(fit$theta)), animal = fit$u[match(ids, rownames(fit$u))])
}

hybrid <- function() {
  x <- rbind(d$X, q$X)
  mother <- c(d$factors$mother, q$factors$mother)
  father <- c(d$factors$father, q$factors$father)
  h <- data.frame(i = match(mother, unique(mother)), j = match(father, unique(father)),
                  y = c(d$y, rep(NA_real_, nrow(q$X))))
  cols <- seq_len(ncol(x) / 2)
  z <- parent_design(x[!duplicated(mother), cols], x[!duplicated(father), -cols], h)
  hybrid_stock(h, z$m, z$f, z$s, is.na(h$y), hybrid_control())
}

diallel <- function() {
  x <- rbind(d$X, q$X)
  mother <- c(d$factors$mother, q$factors$mother)
  father <- c(d$factors$father, q$factors$father)
  cols <- seq_len(ncol(x) / 2)
  parents <- unique(c(mother, father))
  calls <- rbind(x[, cols], x[, -cols])[match(parents, c(mother, father)), ]
  h <- data.frame(i = match(mother, parents), j = match(father, parents),
                  y = c(d$y, rep(NA_real_, nrow(q$X))))
  z <- diallel_design(calls, h)
  hybrid_stock(h, z$general, z$specific, if (is.null(request$p$reciprocal)) NULL else z$reciprocal,
               is.na(h$y), hybrid_control())
}

# AGHmatrix writes its progress to the standard output.
quietly <- function(x) {
  sink(stderr())
  on.exit(sink())
  force(x)
}

pedigree <- function() {
  f <- d$factors
  list(relationship = quietly(Amatrix(data.frame(f$id, f$mother, f$father), ploidy = 2))[f$id, f$id])
}

single_step <- function() {
  K <- lapply(d$kernels, function(k) matrix(k[[2]], length(k[[1]]), dimnames = list(k[[1]], k[[1]])))
  H <- quietly(Hmatrix(K$A, K$G, method = "Martini", tau = if (is.null(request$p$tau)) 1 else request$p$tau,
                       omega = if (is.null(request$p$omega)) 1 else request$p$omega))
  list(relationship = H[rownames(K$A), rownames(K$A)])
}

result <- if (args[1] == "r-aghmatrix-pedigree") {
  pedigree()
} else if (args[1] == "r-aghmatrix-singlestep") {
  single_step()
} else if (args[1] == "r-sommer-animal") {
  animal()
} else if (args[1] == "r-nlme-field") {
  field()
} else if (args[1] == "r-mgcv-spline") {
  spline()
} else if (args[1] == "r-sommer-hybrid") {
  hybrid()
} else if (args[1] == "r-sommer-diallel") {
  diallel()
} else if (args[1] %in% c("r-sommer-network", "r-nlme-network", "r-lme4-correlated")) {
  dat <- data.frame(d$data, y = d$y)
  dat$g <- factor(dat$g)
  if ("trial" %in% names(dat)) dat$trial <- factor(dat$trial)
  structured_stock(dat, request$p$random, request$p$reml)
} else {
  mixed()
}
cat(jsonlite::toJSON(result, digits = NA, auto_unbox = TRUE))
