# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
# Run the declared R splitter or classifier directly or from an R SDK recipe.
# Core sends the controllers' functions and their environment to other R processes, but not the global environment.
script <- sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE))
if (identical(environment(), globalenv())) {
  sys.source(script, new.env())
  quit(save = "no")
}
args <- commandArgs(trailingOnly = TRUE)
stopifnot(length(args) == 3L,
          args[[1L]] %in% c("cli", "sdk", "paired-cli", "paired-sdk", "reference-cli-operator"))
# reference-cli-operator clocks the fit and predict calls of the reference.
direct_operator <- identical(args[[1L]], "reference-cli-operator")
mode <- sub("-operator$", "", args[[1L]])
paired <- startsWith(mode, "paired-")
sdk <- endsWith(mode, "sdk")
if (sdk) source(file.path(dirname(script), "sdk_fit.R"), local = TRUE)
jobs <- jsonlite::read_json(args[[2L]])
if (paired && !sdk) {
  loadNamespace("n4m")
  entries <- grep("/libn4m[.]so([.][0-9]+)*$", readLines("/proc/self/maps"), value = TRUE)
  mapped <- unique(sub("^.*[[:space:]](/[^[:space:]]+)$", "\\1", entries))
  stopifnot(length(mapped) == 1L,
            identical(digest::digest(file = mapped, algo = "sha256"), Sys.getenv("N4M_ANCHORED_LIBRARY_SHA256")))
}

matrix_rows <- function(data) {
  matrix(unlist(data, use.names = FALSE), nrow = length(data), byrow = TRUE)
}

fold_rank <- function(X, options, call = function(f, ...) f(...)) {
  if (options$package == "prospectr") {
    split <- call(prospectr::kenStone, X, k = options$count, metric = "euclid", .center = FALSE, .scale = FALSE)
    train <- split$model
    train[1:2] <- sort(train[1:2])
    heldout <- split$test
  } else {
    heldout <- call(twinning::twin, X, r = options$ratio, u1 = options$start)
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

binding_controller <- function(job, is_split, is_selection) {
  options <- job$binding_options
  constructor <- getExportedValue("n4m", options$constructor)
  if (job$operation == "survival") {
    events <- setNames(as.numeric(unlist(job$options$events)), unlist(job$options$event_sample_ids))
    fit <- function(x, y) {
      stopifnot(!anyDuplicated(rownames(x)), all(rownames(x) %in% names(events)))
      n4m::n4m_estimator_fit(do.call(constructor, options$parameters), x, cbind(y, unname(events[rownames(x)])))
    }
    return(list(fit = fit, predict = function(state, x) stats::predict(state, x)))
  }
  if (is_split) {
    fit <- function(x, y) {
      folded <- n4m::n4m_split(do.call(constructor, options$parameters), x)[[1L]]
      ranks <- integer(nrow(x))
      ranks[folded$train] <- seq_along(folded$train)
      ranks[folded$test] <- -seq_along(folded$test)
      stats::setNames(ranks, rownames(x))
    }
    predict <- function(state, x) unname(state[rownames(x)])
  } else {
    fit <- function(x, y) {
      model <- do.call(constructor, options$parameters)
      if (is_selection) {
        fitted <- n4m::n4m_estimator_fit(model, x, as.matrix(y), fold_ids = unlist(options$fold_ids))
        return(sort(as.integer(n4m::n4m_selected_indices(fitted))))
      }
      n4m::n4m_estimator_fit(model, x, y)
    }
    if (is_selection) {
      predict <- function(state, x) list(selected_columns = as.list(state - 1L), values = unname(x[, state, drop = FALSE]))
    } else {
      predict <- function(state, x) stats::predict(state, x, type = if (job$options$method == "qda") "prob" else "decision")
    }
  }
  list(fit = fit, predict = predict)
}

measure <- function(job) {
  X <- matrix_rows(job$x)
  y <- unlist(job$y)
  ids <- unlist(job$fit_ids)
  rownames(X) <- ids
  options <- job$options
  is_split <- job$operation == "folds"
  is_selection <- job$operation == "selection"
  is_survival <- job$operation == "survival"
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
  } else if (is_survival) {
    source(job$reference_source, local = TRUE)
    events <- setNames(as.numeric(unlist(options$events)), unlist(options$event_sample_ids))
    fit <- function(x, y) {
      stopifnot(!anyDuplicated(rownames(x)), all(rownames(x) %in% names(events)))
      fit_pls_cox_reference(x, y, unname(events[rownames(x)]), options$n_components)
    }
    predict <- predict_pls_cox_reference
    query <- matrix_rows(job$query)
    rownames(query) <- unlist(job$query_ids)
    packages <- c("survival", "pls")
  } else {
    fit <- function(x, y) fit_classifier(x, y, options)
    predict <- function(state, x) class_values(state, x, options$method)
    query <- matrix_rows(job$query)
    rownames(query) <- unlist(job$query_ids)
    packages <- c("pls", "MASS")
  }
  execute <- function(x, target, q, options, recipe, arm, fit, predict) {
    if (!sdk) return(predict(fit(x, target), q))
    task <- if (is_split || is_selection || is_survival) "regression" else "classification"
    fitted <- tempfile(fileext = ".rds")
    on.exit(unlink(fitted))
    # The model of a run gives one value or one class for each row. The complete result of a selector or a classifier is
    # computed with the state that the SDK trained.
    answer <- if (is_split) function(state, X) numeric(nrow(X)) else
      if (is_selection) function(state, X) rowSums(predict(state, X)$values) else
      if (is_survival) predict else function(state, X) max.col(predict(state, X), ties.method = "first") - 1L
    factory <- function(params) {
      stopifnot(identical(params[sort(names(params))], options[sort(names(options))]))
      library_controller(fit, answer, rownames(x), fitted, task = task)
    }
    key <- if (is_survival && arm == "reference") "r.qualification.pls_cox" else paste0("r.qualification.", arm)
    run <- fit_recipe(with_controllers(recipe, setNames(list(factory), key)), unname(x), target, rownames(x))
    values <- nirs4all::nirs4all_predict(run, unname(q))$y_pred
    if (is_survival) return(values)
    for (package in c(packages, if (arm != "reference") "n4m")) loadNamespace(package)
    result <- predict(readRDS(fitted)$state, q)
    if (is_selection) stopifnot(identical(as.numeric(values), as.numeric(rowSums(result$values))))
    if (task == "classification") stopifnot(as.numeric(as.character(values)) == max.col(result, ties.method = "first") - 1L)
    result
  }
  clock <- new.env()
  clocked <- function(f, name) {
    force(f)
    function(...) {
      started <- microbenchmark::get_nanotime()
      on.exit({
        clock$ms[[name]] <- clock$ms[[name]] + (microbenchmark::get_nanotime() - started) / 1e6
        clock$calls[[name]] <- clock$calls[[name]] + 1L
      })
      f(...)
    }
  }
  clock_split <- function(f, ...) {
    # prospectr::kenStone explicitly performs a full GC inside the callable.
    # Time those calls separately while retaining their actual behavior.
    if (options$package == "prospectr") {
      environment(f) <- list2env(list(gc = function(...) {
        started <- microbenchmark::get_nanotime()
        result <- base::gc(...)
        clock$forced_gc_ms <- clock$forced_gc_ms + (microbenchmark::get_nanotime() - started) / 1e6
        result
      }), parent = environment(f))
    }
    clocked(f, "fit")(...)
  }
  record <- function(arm, recipe, configuration, fit_fn, predict_fn) {
    if (direct_operator) {
      clock$ms <- list(fit = 0, predict = 0)
      clock$calls <- list(fit = 0L, predict = 0L)
      clock$forced_gc_ms <- 0
      fit_fn <- if (is_split) function(x, y) stats::setNames(fold_rank(x, options, clock_split), rownames(x)) else
        clocked(fit_fn, "fit")
      if (!is_split && !is_selection) predict_fn <- clocked(predict_fn, "predict")
    }
    started <- microbenchmark::get_nanotime()
    for (fold in job$folds) {
      cal <- unlist(fold$train)
      val <- unlist(fold$validation)
      execute(X[cal, , drop = FALSE], y[cal], X[val, , drop = FALSE], configuration, recipe, arm, fit_fn, predict_fn)
    }
    values <- execute(X, y, query, configuration, recipe, arm, fit_fn, predict_fn)
    elapsed <- (microbenchmark::get_nanotime() - started) / 1e6
    if (direct_operator) clock$ms$fit <- clock$ms$fit - clock$forced_gc_ms
    c(list(values = if (is_selection) values else unname(values), elapsed_ms = elapsed,
           recipe_sha256 = if (sdk) digest::digest(file = recipe, algo = "sha256") else NULL),
      if (direct_operator) list(operator_ms = clock$ms, operator_calls = clock$calls),
      if (direct_operator && is_split && arm == "reference" && options$package == "prospectr") list(forced_gc_ms = clock$forced_gc_ms))
  }
  if (direct_operator) {
    if (is_selection && any(grepl("scores_path|plot[[:space:]]*=[[:space:]]*TRUE|write[.]table|read[.]table",
                                  readLines(options$source)))) {
      stop("The recorded selector performs file or plot I/O inside its reference callable")
    }
    return(list(trials = lapply(seq_len(job$operator_trials), function(i) {
      record("reference", job$recipe, options, fit, predict)
    }), sample_ids = if (is_split) job$fit_ids else job$query_ids))
  }
  if (paired) {
    native <- binding_controller(job, is_split, is_selection)
    run_reference <- function() record("reference", job$recipe, options, fit, predict)
    run_binding <- function() record("methods", job$binding_recipe, job$binding_options, native$fit, native$predict)
    warm <- list(reference = run_reference(), binding = run_binding())
    pairs <- lapply(1:3, function(i) {
      if (i %% 2L) list(reference = run_reference(), binding = run_binding()) else
        list(binding = run_binding(), reference = run_reference())
    })
    if (!sdk) return(list(pairs = c(list(warm), pairs),
                         sample_ids = if (is_split) job$fit_ids else job$query_ids))
    return(list(pairs = pairs, sdk_version = as.character(utils::packageVersion("nirs4all")),
                sample_ids = if (is_split) job$fit_ids else job$query_ids))
  }
  c(record("reference", job$recipe, options, fit, predict), list(
       runtime = list(R = as.character(getRversion()),
                      packages = as.list(stats::setNames(vapply(packages, function(p) as.character(utils::packageVersion(p)), ""), packages))),
       sample_ids = if (is_split) job$fit_ids else job$query_ids))
}
results <- lapply(jobs, function(job) {
  tryCatch(measure(job), error = function(problem) list(error = conditionMessage(problem)))
})
writeLines(jsonlite::toJSON(results, auto_unbox = TRUE, digits = I(17), null = "null"), args[[3L]])
