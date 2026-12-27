# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
# The calls of the installed R SDK that the qualification drivers share.

# Train a recipe on all the rows. The final model is the measurement. A run also needs one fold, which holds out the first row.
fit_recipe <- function(recipe, X, y, ids, ...) {
  fold <- list(fold_id = "fold0", train_sample_ids = ids[-1L], validation_sample_ids = ids[1L])
  nirs4all::nirs4all_run(recipe, nirs4all::nirs4all_dataset(X, y, ids, folds = list(fold), ...),
                         save_artifacts = FALSE, save_charts = FALSE)
}

# A controller of `fit(X, y)` and `predict(state, X)`. Core calls them in other R processes. The one that predicts has not
# run the fit, so it loads the packages that the fit loaded. These processes do not receive the global environment: a driver
# whose functions read its own variables runs in an environment of its own. The last fit, that of the final model, leaves
# its rows and its state in the file `record`.
library_controller <- function(fit, predict, record = NULL, ...) {
  force(fit)
  force(predict)
  force(record)
  nirs4all::nirs4all_controller(function(X, y) {
    state <- fit(X, y)
    if (!is.null(record)) saveRDS(list(X = X, y = y, state = state), record)
    list(state = state, packages = loadedNamespaces())
  }, function(model, X) {
    for (package in model$packages) loadNamespace(package)
    predict(model$state, X)
  }, ...)
}

# The fitted Methods steps of an exported model, in the order of the recipe: the method, the role and the N4ME bytes.
fitted_steps <- function(path) {
  folder <- tempfile("n4a-")
  on.exit(unlink(folder, recursive = TRUE))
  utils::unzip(path, exdir = folder)
  bundle <- jsonlite::read_json(file.path(folder, "dagml", "model.json"))$execution_bundle
  steps <- lapply(bundle$refit_artifacts, function(one) {
    state <- one$artifact$native_estimator_descriptor
    file <- list.files(folder, paste0("^", state$artifact_sha256, "[.]bin$"), recursive = TRUE, full.names = TRUE)
    list(node = one$node_id, method_id = state$method_id, role = state$roles[[1L]],
         n4me = readBin(file, raw(), file.size(file)))
  })
  steps[order(as.integer(sub(".*[.]", "", vapply(steps, `[[`, "", "node"))))]
}
