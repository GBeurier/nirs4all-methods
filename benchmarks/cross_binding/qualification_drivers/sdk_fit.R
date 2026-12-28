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
# whose functions read its own variables runs in an environment of its own. Only the final model, trained on all the rows
# `ids`, calls `fit`, with these row names; the model of the fold gives the first target. The final fit leaves its rows and
# its state in the file `record`.
library_controller <- function(fit, predict, ids, record = NULL, ...) {
  force(fit)
  force(predict)
  force(ids)
  force(record)
  nirs4all::nirs4all_controller(function(X, y) {
    if (nrow(X) < length(ids)) return(list(first = if (is.matrix(y)) y[1L, , drop = FALSE] else y[1L]))
    rownames(X) <- ids
    state <- fit(X, y)
    if (!is.null(record)) saveRDS(list(X = X, y = y, state = state), record)
    list(state = state, packages = loadedNamespaces())
  }, function(model, X) {
    if (is.matrix(model$first)) return(model$first[rep(1L, nrow(X)), , drop = FALSE])
    if (!is.null(model$first)) return(rep(model$first, nrow(X)))
    for (package in model$packages) loadNamespace(package)
    predict(model$state, X)
  }, ...)
}

# The steps of a recipe file whose model class is one of `controllers`, functions of the parameters, use that controller.
with_controllers <- function(path, controllers) {
  lapply(jsonlite::read_json(path)$pipeline, function(step) {
    build <- if (is.list(step$model)) controllers[[step$model$class]]
    if (!is.null(build)) step$model <- build(step$model$params)
    step
  })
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
    # The model of the recipe is the last role of a method that also transforms, such as PLS.
    role <- if (startsWith(one$node_id, "model:")) length(state$roles) else 1L
    list(node = one$node_id, method_id = state$method_id, role = state$roles[[role]],
         n4me = readBin(file, raw(), file.size(file)))
  })
  steps[order(as.integer(sub(".*[.]", "", vapply(steps, `[[`, "", "node"))))]
}
