# One stock call on the same labelled inputs that the Python role received.
source(file.path(dirname(sub("^--file=", "", grep("^--file=", commandArgs(), value = TRUE)[1])),
                 "stock_fits.R"))
args <- commandArgs(trailingOnly = TRUE)
pkg <- strsplit(args[1], "-")[[1]][2]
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

result <- if (args[1] == "r-sommer-hybrid") {
  hybrid()
} else if (args[1] %in% c("r-sommer-network", "r-nlme-network", "r-lme4-correlated")) {
  dat <- data.frame(d$data, y = d$y)
  dat$g <- factor(dat$g)
  if ("trial" %in% names(dat)) dat$trial <- factor(dat$trial)
  structured_stock(dat, request$p$random, request$p$reml)
} else {
  mixed()
}
cat(jsonlite::toJSON(result, digits = NA, auto_unbox = TRUE))
