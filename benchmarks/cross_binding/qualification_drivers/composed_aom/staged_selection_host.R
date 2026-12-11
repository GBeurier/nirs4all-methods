# SPDX-License-Identifier: AGPL-3.0-or-later

suppressPackageStartupMessages({
    library(n4m)
    library(nirs4all)
})
args <- commandArgs(trailingOnly = TRUE)
dyn.load(args[[2L]])

fixtures <- jsonlite::fromJSON(args[[1L]], simplifyVector = FALSE)
standalone <- "cli" %in% args
libs <- unique(sub("^.*? (/)", "/", grep("/libn4m[.]so", readLines("/proc/self/maps"), value = TRUE), perl = TRUE))
stopifnot(length(libs) == 1L)
runtime_sha256 <- digest::digest(file = libs[[1L]], algo = "sha256")
stopifnot(runtime_sha256 == Sys.getenv("N4M_EXPECTED_LIBRARY_SHA256"))

matrix_of <- function(value) do.call(rbind, lapply(value, unlist, use.names = FALSE))

operators <- c(identity = 0L, finite_difference = 15L, detrend_poly = 7L)
describe_candidate <- function(candidate) {
  chain <- candidate$params$chain
  parameters <- lapply(chain, function(op) as.numeric(op[[2]]))
  kinds <- vapply(chain, function(op) {
    kind <- op[[1]]
    if (is.character(kind)) as.integer(operators[kind]) else as.integer(kind)
  }, integer(1))
  defaults <- list(op_kinds = kinds,
                   param_offsets = c(0L, cumsum(lengths(parameters))),
                   chain_params = as.numeric(unlist(parameters)),
                   scale_x = FALSE, scale_y = FALSE)
  if (is.null(candidate$params$fit)) defaults else modifyList(defaults, candidate$params$fit)
}

measure <- function(fixture) {
    train <- matrix_of(fixture$x)
    targets <- as.numeric(unlist(fixture$y, use.names = FALSE))
    query <- matrix_of(fixture$holdout)
    ids <- unlist(fixture$calibration_ids, use.names = FALSE)
    rownames(train) <- ids
    owner_request <- as.character(jsonlite::toJSON(fixture$request, auto_unbox = TRUE, digits = NA, null = "null"))
    alias <- "r.methods.staged_selection"
    file <- tempfile(fileext = ".json")
    on.exit(unlink(file), add = TRUE)
    jsonlite::write_json(
        list(pipeline = list(list(model = list(class = alias, params = list(request_json = owner_request))))),
        file, auto_unbox = TRUE, digits = NA
    )
    outcome <- NULL
    make_controller <- function(params) {
        stopifnot(identical(params$request_json, owner_request))
        fit <- function(X, Y) {
            stopifnot(identical(X, train), identical(as.double(Y), targets))
            calibration <- list(x = X, y = as.numeric(Y), calibration_ids = ids)
            x <- y <- scope <- each <- fold_ids <- fitted <- NULL
            invoke <- function(text) {
                task <- jsonlite::fromJSON(text, simplifyVector = FALSE)
  reply <- list(fold_set_fingerprint = task$fold_set_fingerprint)
  if (task$operation == "plan") {
    scope <<- task$fold_set_fingerprint
    sample_ids <- unlist(task$fold_set$sample_ids)
    index <- match(sample_ids, calibration$calibration_ids)
    stopifnot(!anyNA(index), length(index) == length(calibration$calibration_ids))
    x <<- calibration$x[index, , drop = FALSE]
    y <<- calibration$y[index]
    each <<- lapply(task$fold_set$folds, function(fold) unlist(fold$validation_sample_ids))
    fold_ids <<- rep(seq_along(each) - 1L, lengths(each))[match(sample_ids, unlist(each))]
    reply$operation <- "ready"
  } else if (task$operation == "refit") {
    stopifnot(identical(scope, task$fold_set_fingerprint))
    candidate <- task$candidate
    model <- do.call(n4m_aom_chain_fixed_fit,
      c(describe_candidate(candidate),
        list(head = candidate$group, param = candidate$params$parameter)))
    fitted <<- n4m_estimator_fit(model, x, y)
    reply$operation <- "fitted"
    reply$candidate_id <- candidate$id
    reply$model <- list(handle = 1L, kind = "model", owner_controller = "controller:methods.aom")
  } else {
    stopifnot(identical(scope, task$fold_set_fingerprint),
              task$operation %in% c("screen", "exact_score"))
    reply$operation <- "scores"
    reply$scores <- lapply(task$candidates, function(candidate) {
      params <- describe_candidate(candidate)
      ridge <- candidate$group == "ridge"
      if (!is.null(task$policy)) params <- modifyList(params, task$policy)
      role <- do.call(n4m_aom_chain_scores, c(params, list(
        chain_offsets = c(0L, length(params$op_kinds)), cv = length(each),
        heads = candidate$group,
        ridge_lambdas = if (ridge) candidate$params$parameter else numeric(),
        pls_components = if (!ridge) candidate$params$parameter else integer()
      )))
      result <- n4m_run(role, x, y, fold_ids = fold_ids)
      stopifnot(result$score_only == 1, nrow(result$candidate_scores) == 1L)
      list(candidate_id = candidate$id, loss = result$candidate_scores[1, 5])
    })
  }

                as.character(jsonlite::toJSON(reply, auto_unbox = TRUE, digits = NA))
            }
            outcome <<- jsonlite::fromJSON(
                .Call("n4a_r_execute_staged_selection", params$request_json, invoke), simplifyVector = FALSE
            )
            fitted
        }
        nirs4all_controller(fit, function(state, X) as.numeric(predict(state, X)), alias)
    }
    started <- microbenchmark::get_nanotime()
    if (standalone) {
        controller <- make_controller(list(request_json = owner_request))
        fitted <- controller$fit(train, targets)
        predictions <- controller$predict(fitted, query)
    } else {
        fitted <- nirs4all_fit(nirs4all_r_pipeline_from_recipe(file, setNames(list(make_controller), alias)), train, targets)
        predictions <- nirs4all_predict(fitted, query)
    }
    elapsed <- (microbenchmark::get_nanotime() - started) / 1e6
    delta <- max(abs(predictions - as.numeric(unlist(fixture$predictions))))
    stopifnot(outcome$winner$candidate_id == fixture$outcome$winner$candidate_id, delta < 1e-10)
    list(method = fixture$request$method_id, fit_ids = I(ids), delta = delta,
         scenario_key = fixture$scenario_key, partition = fixture$partition,
         native_library_sha256 = runtime_sha256,
         predictions = unname(predictions), elapsed_ms = elapsed,
         entry_point = if (standalone) "Rscript / n4m" else "nirs4all_r_pipeline_from_recipe / nirs4all_fit / nirs4all_predict",
         recipe_sha256 = digest::digest(file = file, algo = "sha256"), outcome = outcome)
}
cat(jsonlite::toJSON(lapply(fixtures, measure), auto_unbox = TRUE, digits = NA))
