# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
# Run the declared R splitter or classifier directly or from an R SDK recipe.
args <- commandArgs(trailingOnly = TRUE)
stopifnot(length(args) == 3L, args[[1L]] %in% c("cli", "sdk"))
sdk <- args[[1L]] == "sdk"
jobs <- jsonlite::read_json(args[[2L]])

matrix_rows <- function(data) {
  matrix(unlist(data, use.names = FALSE), nrow = length(data), byrow = TRUE)
}

fold_rank <- function(X, options) {
  if (options$package == "prospectr") {
    split <- prospectr::kenStone(X, k = options$count, metric = "euclid", .center = FALSE, .scale = FALSE)
    train <- split$model
    train[1:2] <- sort(train[1:2])
    heldout <- split$test
  } else {
    heldout <- twinning::twin(X, r = options$ratio, u1 = options$start)
    train <- setdiff(seq_len(nrow(X)), heldout)
  }
  stopifnot(identical(sort(as.integer(c(train, heldout))), seq_len(nrow(X))))
  ranks <- integer(nrow(X))
  ranks[train] <- seq_along(train)
  ranks[heldout] <- -seq_along(heldout)
  ranks
}

fit_classifier <- function(X, y, options) {
  labels <- factor(as.vector(y), levels = 0:2)
  latent <- pls::simpls.fit(X, stats::model.matrix(~ labels - 1L), ncomp = options$n_components, center = TRUE)
  model <- switch(options$method, lda = MASS::lda(latent$scores, labels, method = "moment"),
                  qda = MASS::qda(latent$scores, labels, method = "moment"))
  list(latent = latent, model = model)
}

class_values <- function(state, X, method) {
  latent <- state$latent
  model <- state$model
  z <- sweep(X, 2L, latent$Xmeans, "-") %*% latent$projection
  if (method == "qda") {
    return(stats::predict(model, z)$posterior)
  }
  means <- model$means %*% model$scaling
  sweep((z %*% model$scaling) %*% t(means), 2L, log(model$prior) - rowSums(means^2) / 2, "+")
}

measure <- function(job) {
  X <- matrix_rows(job$x)
  y <- unlist(job$y)
  ids <- unlist(job$fit_ids)
  rownames(X) <- ids
  options <- job$options
  is_split <- job$operation == "folds"
  is_selection <- job$operation == "selection"
  if (is_split) {
    fit <- function(x, y) stats::setNames(fold_rank(x, options), rownames(x))
    predict <- function(state, x) unname(state[rownames(x)])
    query <- X
    packages <- options$package
  } else if (is_selection) {
    stopifnot(identical(digest::digest(file = options$source, algo = "sha256"), options$source_sha256))
    selector <- new.env()
    sys.source(options$source, envir = selector)
    fit <- function(x, y) selector$select_features(x, as.matrix(y))
    predict <- function(state, x) list(selected_columns = as.list(state - 1L), values = unname(x[, state, drop = FALSE]))
    query <- matrix_rows(job$query)
    rownames(query) <- unlist(job$query_ids)
    packages <- options$package
  } else {
    fit <- function(x, y) fit_classifier(x, y, options)
    predict <- function(state, x) class_values(state, x, options$method)
    query <- matrix_rows(job$query)
    rownames(query) <- unlist(job$query_ids)
    packages <- c("pls", "MASS")
  }
  execute <- function(x, target, q, options) {
    if (!sdk) return(predict(fit(x, target), q))
    observed <- NULL
    factory <- function(params) {
      stopifnot(identical(params, options))
      if (is_split) return(nirs4all::nirs4all_controller(fit, predict, name = "Qualification reference"))
      if (is_selection) return(nirs4all::nirs4all_controller(fit, function(state, X) {
        observed <<- predict(state, X)
        rowSums(observed$values)
      }, name = "Qualification reference"))
      nirs4all::nirs4all_controller(fit, function(state, X) {
        observed <<- predict(state, X)
        factor(max.col(observed, ties.method = "first") - 1L, levels = 0:2)
      }, name = "Qualification reference", task = "classification")
    }
    pipeline <- nirs4all::nirs4all_r_pipeline_from_recipe(job$recipe, list(r.qualification.reference = factory))
    y <- if (is_split || is_selection) target else factor(target, levels = 0:2)
    result <- nirs4all::nirs4all_predict(nirs4all::nirs4all_fit(pipeline, x, y), q)
    if (is_split) result else observed
  }
  started <- microbenchmark::get_nanotime()
  for (fold in job$folds) {
    cal <- unlist(fold$train)
    val <- unlist(fold$validation)
    execute(X[cal, , drop = FALSE], y[cal], X[val, , drop = FALSE], options)
  }
  values <- execute(X, y, query, options)
  elapsed <- (microbenchmark::get_nanotime() - started) / 1e6
  list(values = if (is_selection) values else unname(values), elapsed_ms = elapsed,
       runtime = list(R = as.character(getRversion()),
                      packages = as.list(stats::setNames(vapply(packages, function(p) as.character(utils::packageVersion(p)), ""), packages))),
       sample_ids = if (is_split) job$fit_ids else job$query_ids,
       recipe_sha256 = if (sdk) digest::digest(file = job$recipe, algo = "sha256") else NULL)
}
results <- lapply(jobs, function(job) {
  tryCatch(measure(job), error = function(problem) list(error = conditionMessage(problem)))
})
writeLines(jsonlite::toJSON(results, auto_unbox = TRUE, digits = I(17), null = "null"), args[[3L]])
