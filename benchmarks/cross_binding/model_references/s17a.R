# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
source(file.path(dirname(sub("--file=", "", grep("--file=", commandArgs(FALSE), value = TRUE))),
                 "common.R"))
job <- read_job(commandArgs(trailingOnly = TRUE)[[1L]])
a <- job$arrays
p <- job$params
X <- a$X
query <- a$query

if (p$call == "glmboost") {
  colnames(X) <- colnames(query) <- paste0("V", seq_len(ncol(X)))
  fit <- mboost::glmboost(X, as.numeric(a$Y), center = p$center, offset = p$offset,
                          family = mboost::Gaussian(),
                          control = mboost::boost_control(mstop = p$mstop, nu = p$nu))
  values <- predict(fit, newdata = query)
  package <- "mboost"
} else if (p$call %in% c("plslda", "plsqda")) {
  fun <- getExportedValue("rchemo", p$call)
  # The sorted labels are consecutive integers, encoded as strings for rchemo.
  fit <- fun(X, as.character(a$labels), nlv = p$nlv, prior = "prop",
             Xscaling = "none", Yscaling = "none")
  prediction <- predict(fit, query)
  values <- if (p$call == "plslda") as.numeric(prediction$pred) else prediction$posterior
  package <- "rchemo"
} else if (p$call == "dkplsr") {
  args <- if (p$kernel == "kpol") {
    list(degree = p$degree, gamma = p$gamma, coef0 = p$coef0)
  } else if (p$kernel == "ktanh") {
    list(gamma = p$gamma, coef0 = p$coef0)
  } else {
    list(gamma = p$gamma)
  }
  fit <- do.call(rchemo::dkplsr, c(list(X = X, Y = a$Y, nlv = p$nlv,
                                       kern = paste0("rchemo::", p$kernel)), args))
  values <- predict(fit, query)$pred
  package <- "rchemo"
} else if (p$call == "prep.norm") {
  values <- mdatools::prep.norm(query, type = p$type)
  package <- "mdatools"
} else if (p$call == "prep.ref2km") {
  values <- mdatools::prep.ref2km(query)
  package <- "mdatools"
} else if (p$call == "gapDer") {
  values <- prospectr::gapDer(query, m = p$order, w = p$gap, s = p$segment,
                            delta.wav = p$delta)
  package <- "prospectr"
} else if (p$call == "ds") {
  fit <- specProc::ds(a$target, X, ncomp = p$ncomp, tol = p$tol)
  values <- predict(fit, query)
  package <- "specProc"
} else if (p$call == "pds") {
  fit <- specProc::pds(a$target, X, win = p$win, ncomp = p$ncomp, alpha = p$alpha)
  values <- predict(fit, query)
  package <- "specProc"
} else if (p$call %in% c("psnv", "lsnv", "lmsc")) {
  values <- switch(p$call,
    psnv = PSNV::psnv(query, p$size, method = "simple"),
    lsnv = PSNV::lsnv(query, p$size),
    lmsc = PSNV::lmsc(query, p$size, as.numeric(a$reference))
  )
  package <- "PSNV"
} else if (p$call == "RobScale") {
  values <- t(DescTools::RobScale(t(query), center = p$center, scale = p$scale))
  package <- "DescTools"
} else {
  stop("unknown published reference")
}
versions <- package_versions(package)
versions[[package]] <- utils::packageDescription(package)$Version
write_result(job$dir, list(value = values), versions)
