library(n4m)

emit <- function(id, values) {
  hex <- vapply(as.double(values), function(value) {
    paste(sprintf("%02x", as.integer(writeBin(value, raw(), endian = "big"))), collapse = "")
  }, character(1))
  cat("FANOVA", id, hex, "\n", sep = " ")
}
cat("N4M_DEDICATED_RUNTIME r\n")
x <- cbind(rep(c(0, 0, 1, 1), 8), rep(c(0, 1), 16))
a <- x[, 1L]
b <- x[, 2L]
bounds <- rbind(c(0, 1), c(0, 1))
plans <- list(main_only = 2 * a + b, interaction = 2 * a + b + 3 * a * b, constant = rep(2, 32))
for (id in names(plans)) {
  y <- plans[[id]]
  val_x <- if (id != "constant") x[1:4, ]
  val_y <- if (id != "constant") y[1:4]
  fit <- fanova(x, y, c(0, 2), bounds, val_x, val_y, num_trees = 12,
                seed = "9007199254740993", max_order = if (id == "main_only") 1 else 2)
  if (identical(fit$reason, "fanova_backend_not_compiled")) {
    emit("backend_off", 0)
    break
  }
  stopifnot(if (id == "constant") fit$state == "unavailable" else fit$state == "ready")
  emit(id, c(t(fit$main_effects), aperm(fit$pair_effects, c(3, 2, 1)), unlist(fit$diagnostics)))
}
