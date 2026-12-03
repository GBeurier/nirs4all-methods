library(n4m)

emit <- function(id, values) {
  hex <- vapply(as.double(values), function(value) {
    paste(sprintf("%02x", as.integer(writeBin(value, raw(), endian = "big"))), collapse = "")
  }, character(1))
  cat("MIXED", id, hex, "\n", sep = " ")
}
cat("N4M_DEDICATED_RUNTIME r\n")
i <- rep(0:5, each = 4)
j <- rep(0:3, 6)
x <- cbind(1, j - 1)
y <- 3 + 2 * (j - 1) + c(-2, .5, 1.5, -1, 2, 0)[i + 1] + ((i * 3 + j * 5) %% 7 - 3) / 8
groups <- paste0("900719925474099", i + 3L)
plans <- list(ml = list(x, FALSE), reml = list(x, TRUE),
              rank_deficient = list(cbind(1, rep(1, length(j))), TRUE))
for (id in names(plans)) {
  fit <- mixed_effects(plans[[id]][[1L]], y, groups, reml = plans[[id]][[2L]])
  if (identical(fit$reason, "mixed_effects_backend_not_compiled")) {
    emit("backend_off", 0)
    break
  }
  stopifnot(if (id == "rank_deficient") fit$state == "unavailable" else fit$state == "ready")
  emit(id, c(fit$beta, t(fit$covariance), fit$standard_errors, fit$variances, unlist(fit$diagnostics)))
}
