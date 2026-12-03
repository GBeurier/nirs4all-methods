# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
library(n4m)
fixture <- jsonlite::fromJSON(commandArgs(trailingOnly = TRUE)[[1L]], simplifyDataFrame = FALSE)
x <- fixture$x_train
y <- fixture$y_train
query <- fixture$x_test
folds <- fixture$fold_ids
models <- lapply(fixture$base_models, function(spec) {
  stopifnot(spec$method_id == "aom_pop.aom_chain_sweep")
  n4m_estimator_fit(do.call(n4m_aom_chain_sweep, spec$params), x, y, fold_ids = folds)
})
diagnostics <- lapply(models, n4m_fit_result)
stopifnot(all(vapply(diagnostics, function(d) all(d$fold_ids == folds), logical(1L))))
oof <- do.call(cbind, lapply(diagnostics, function(d) d$oof_predictions))
bases <- do.call(cbind, lapply(models, predict, newdata = query))
stopifnot(fixture$meta_model$method_id == "models.regularized.ridge")
meta <- n4m_estimator_fit(do.call(n4m_ridge, fixture$meta_model$params), oof, y)
pred <- predict(meta, bases)
for (name in c("oof_predictions", "base_predictions", "predictions")) {
  actual <- switch(name, oof_predictions = oof, base_predictions = bases, predictions = pred)
  expected <- fixture[[name]]
  stopifnot(length(actual) == length(expected), all(is.finite(actual)),
            all(abs(actual - expected) <= 2e-8 * (1 + abs(expected))))
  cat(sprintf("r %s %.17e\n", name, max(abs(actual - expected))))
}
