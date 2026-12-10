# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
# Run typed Methods diagnostics through the nirs4all R SDK.
#
# Every route calls nirs4all_fit() on a pipeline whose learner is a
# qualification nirs4all_controller. The SDK validates and delivers the
# sample-aligned rows; the controller records exactly what it receives and
# computes the diagnostic from those rows with the typed n4m R API (route
# "binding") or with base R (route "reference"). Routes with an evaluation
# role also call nirs4all_predict() on the held-out rows. The controller keeps
# no fitted state, so nothing fitted reaches the archive.
#
# Extended routes return the packed vector of the Python profile layout
# (benchmarks/cross_binding/diagnostic_live_cases.py, binding()); preflight
# routes return named fields as run_diagnostic_qualification.binding() does,
# and supplemental routes the named fields of run_r_diagnostic_supplements.R.
# When the SDK refuses the rows before fit, the binding route also calls its
# adapter directly on the archived rows (outside the SDK) to record whether the
# refusal belongs to the SDK contract.
args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 1L) stop("Usage: Rscript run_r_diagnostic_cohort.R PLAN", call. = FALSE)
plan <- jsonlite::read_json(args[[1L]])
direct <- isTRUE(plan$kind %in% c("standalone", "multiblock_standalone"))
if (direct) {
  suppressPackageStartupMessages(library(n4m))
} else {
  suppressPackageStartupMessages(library(nirs4all))
}
native_path <- Sys.getenv("N4M_QUALIFICATION_R_NATIVE_LIBRARY")
entries <- grep("/libn4m[.]so([.][0-9]+)*$", readLines("/proc/self/maps"), value = TRUE)
mapped <- unique(normalizePath(sub("^[^/]*", "", entries), mustWork = TRUE))
if (!nzchar(native_path) || !identical(mapped, normalizePath(native_path, mustWork = TRUE))) {
  stop("The R binding did not load exactly the requested Methods library.", call. = FALSE)
}
driver <- sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE))
source(file.path(dirname(normalizePath(driver, mustWork = TRUE)),
                 "run_r_diagnostic_supplements.R"))
version_of <- function(package) as.character(utils::packageVersion(package))
runtime <- list(
  R = paste(R.version$major, R.version$minor, sep = "."),
  sdk = if (direct) NULL else "nirs4all-r",
  sdk_version = if (direct) NULL else version_of("nirs4all"),
  sdk_library = if (direct) NULL else normalizePath(find.package("nirs4all"), mustWork = TRUE),
  entrypoint = if (direct) "n4m public binding" else "nirs4all::nirs4all_fit",
  n4m_r_version = version_of("n4m"),
  n4m_r_library = normalizePath(find.package("n4m"), mustWork = TRUE),
  native_library = mapped,
  native_sha256 = digest::digest(file = mapped, algo = "sha256"),
  stats_version = version_of("stats"))

# ---- typed tensors ---------------------------------------------------------

decode <- function(tensor) {
  values <- vapply(tensor$values, function(value) {
    if (is.null(value)) return(NaN)
    if (is.character(value)) {
      if (identical(value, "inf")) return(Inf)
      if (identical(value, "-inf")) return(-Inf)
      stop("Unexpected tensor value", call. = FALSE)
    }
    as.numeric(value)
  }, numeric(1))
  shape <- as.integer(unlist(tensor$shape))
  if (length(shape) <= 1L) return(values)
  if (length(shape) == 2L) return(matrix(values, shape[[1L]], shape[[2L]], byrow = TRUE))
  aperm(array(values, rev(shape)), rev(seq_along(shape)))
}

# Row-major values with explicit shape; non-finite values stay distinguishable.
row_major <- function(value) {
  value <- unclass(value)
  dims <- dim(value)
  if (is.null(dims) || length(dims) == 1L) return(as.numeric(value))
  as.numeric(aperm(value, rev(seq_along(dims))))
}
# JSON tokens: null is NaN; "inf", "-inf" and "-0.0" keep values that jsonlite
# would otherwise write as Python-incompatible or sign-losing numbers ("-0").
encode <- function(values) {
  lapply(as.numeric(values), function(value) {
    if (is.nan(value) || is.na(value)) return(NULL)
    if (is.infinite(value)) return(if (value > 0) "inf" else "-inf")
    if (value == 0 && 1 / value < 0) return("-0.0")
    value
  })
}
# R has no scalars: adapters mark the fields their typed API returns as one value.
scalar <- function(value) {
  if (length(value) != 1L) stop("Expected one value", call. = FALSE)
  structure(as.numeric(value), n4m_scalar = TRUE)
}
field <- function(value) {
  dims <- dim(unclass(value))
  shape <- if (isTRUE(attr(value, "n4m_scalar"))) list() else
    as.list(if (is.null(dims)) length(value) else dims)
  list(shape = shape,
       values = encode(row_major(value)))
}
rows <- function(X) unname(lapply(seq_len(nrow(X)), function(i) encode(X[i, ])))
vec <- function(value) as.numeric(unlist(value))
flag <- function(value) isTRUE(as.logical(value))
exact_labels <- function(values) {
  vapply(values, function(value) {
    if (is.list(value)) return(value$integer_decimal)
    if (!is.numeric(value) || !is.finite(value) || abs(value) > 2^53 || trunc(value) != value)
      stop("Expected an exact integer label or a signed decimal label record", call. = FALSE)
    sprintf("%.0f", value)
  }, character(1))
}

with_operands <- function(values, operands) {
  attr(values, "effective_operands") <- lapply(operands, as.list)
  values
}

# ---- Methods R binding adapters ---------------------------------------------

procedure_fields <- list(
  "diagnostics.pca_reference_qc" = c("eigenvalues", "pca_q_values", "pca_t2_values",
                                     "exact_full_moments_status"),
  "diagnostics.spectral_events_qc" = c("jump_count_values", "spike_count_values",
    "global_jump_count", "global_spike_count", "global_jump_fraction",
    "global_spike_fraction", "declared_clip_count_status"),
  "diagnostics.spectral_reference_qc" = c("rms_values", "affine_offset_values",
    "affine_gain_values", "affine_residual_rms_values", "sam_values", "rms_p95",
    "affine_abs_offset_p95"),
  "diagnostics.spectral_noise_proxy" = c("noise_sigma_values", "global_noise_sigma",
    "global_signal_noise_ratio", "global_signal_noise_db"),
  "diagnostics.approximate_press" = c("press_per_component", "rmse_per_component",
                                      "selected_n_components"),
  "diagnostics.model_selection" = c("mean_rmse_per_component", "best_n_components",
    "one_se_n_components", "one_se_standard_error", "one_se_threshold"),
  "diagnostics.pls_diagnostics" = c("t2", "q", "dmodx", "n_components",
    "n_latent_directions", "n_features", "dmodx_reference_degenerate"),
  "diagnostics.pls_monitoring" = c("t2", "q", "t2_reference", "q_reference", "t2_alarms",
    "q_alarms", "any_alarms", "t2_threshold", "q_threshold", "alpha"),
  "utilities.transfer_metrics" = c("grassmann_distance", "evr_source", "evr_target",
    "cka_similarity", "rv_coefficient", "trustworthiness", "procrustes_disparity"),
  "utilities.ragged_summary" = c("features", "presence"),
  "utilities.hotelling_t2" = c("t2", "ucl"),
  "utilities.q_residuals" = c("q", "ucl"),
  "utilities.moments" = c("n_samples", "n_features", "n_targets", "x_sum", "y_sum", "xtx",
    "xty", "yty", "x_mean", "y_mean", "cxx", "cxy", "cyy"),
  # Each kind's block ends with its global scalars.
  "diagnostics.spectral_population_events_qc" = unlist(lapply(c("jump", "spike"),
    function(kind) c(paste0(kind, c("_eligible_counts", "_band_counts", "_band_evaluated",
                                    "_count_values", "_fraction_values")),
                     paste0("global_", kind, c("_count", "_eligible", "_fraction"))))))

# Generic native procedure, as method_class(method)(**params).run(x, target, X_target=...).
procedure <- function(method, X, target, target_domain, params) {
  object <- do.call(n4m::n4m_constructor(method),
                    lapply(params, function(value) if (is.list(value)) vec(value) else value))
  call <- list(object, X, target)
  if (!is.null(target_domain)) call$X_target <- target_domain
  result <- do.call(n4m::n4m_run, call)
  names <- procedure_fields[[method]]
  if (identical(method, "diagnostics.local_density")) {
    names <- "lof_status"
    if (any(result$lof_status == 0)) names <- c(names, "lof_values", "effective_neighbors")
  }
  missing <- setdiff(names, names(result))
  if (length(missing)) stop("Missing procedure outputs: ", paste(missing, collapse = ", "),
                            call. = FALSE)
  unlist(lapply(names, function(name) row_major(result[[name]])))
}

binding_packed <- function(method, d, params) {
  X <- d[["X"]]
  switch(method,
    "diagnostics.bh_adjust" = n4m::bh_adjust(X[, 1L]),
    "diagnostics.holm_adjust" = n4m::holm_adjust(X[, 1L]),
    "diagnostics.adjusted_rand_index" = {
      a <- exact_labels(params$labels_a)
      b <- exact_labels(params$labels_b)
      result <- n4m::n4m_run(n4m::n4m_adjusted_rand_index(), X, labels = a, groups = b)
      with_operands(result$ari, list(labels_a = a, labels_b = b))
    },
    "diagnostics.cluster_jaccard_matrix" = {
      a <- exact_labels(params$labels_a)
      b <- exact_labels(params$labels_b)
      object <- n4m::n4m_cluster_jaccard_matrix(params$clusters_a, params$clusters_b)
      result <- n4m::n4m_run(object, X, labels = a, groups = b)
      values <- c(row_major(result$jaccard), row_major(result$intersections),
                  result$sizes_a, result$sizes_b)
      with_operands(values, list(labels_a = a, labels_b = b))
    },
    "diagnostics.factor_association_exact" = {
      groups <- exact_labels(params$groups)
      object <- n4m::n4m_factor_association_exact(flag(params$categorical), params$max_arrangements)
      result <- n4m::n4m_run(object, X, d[["target"]], labels = groups)
      values <- c(result$arrangements, result$p_value, result$min_p_value, result$max_statistic)
      with_operands(values, list(groups = groups))
    },
    "diagnostics.regression_scores" = unname(n4m::regression_scores(X[, 1L], d[["target"]])),
    "diagnostics.regression_metrics" = {
      # The native procedure takes predictions as X and reference values as y.
      result <- n4m::n4m_run(n4m::n4m_regression_metrics(), matrix(d[["target"]]), X[, 1L])
      packed <- vapply(c("rmse", "mae", "bias", "sep", "rpd", "rpiq", "r2", "nrmse"),
                       function(name) result[[name]], numeric(1))
      packed[5:6][is.infinite(packed[5:6]) & packed[5:6] > 0] <- -1
      unname(packed)
    },
    "model_selection.ranking" = {
      result <- n4m::rank_scores(X, matrix(1, nrow(X), ncol(X)))
      c(result$candidates[, "mean_rank"], result$summary[["friedman_statistic"]],
        result$summary[["friedman_p_value"]])
    },
    "model_selection.relative_gain" = {
      result <- n4m::paired_relative_gain(X[, 1L], X[, 2L], rep(1, nrow(X)),
                                          variances = X[, 3L])
      vapply(c("n", "mean_gain", "sample_sd", "pooled_gain", "standard_error",
               "tau_squared", "q", "i_squared"), function(name) result[[name]], numeric(1),
             USE.NAMES = FALSE)
    },
    "diagnostics.group_means" = {
      result <- n4m::group_means(X, vec(params[["codes"]]), params[["n_groups"]])
      row_major(cbind(result$means, result$counts))
    },
    "diagnostics.variance_components" = {
      result <- n4m::variance_components(X, vec(params[["groups"]]))
      row_major(cbind(result$estimates[, 1:3, drop = FALSE],
                      result$bounds[, 1:2, drop = FALSE]))
    },
    "diagnostics.correlation_test" = unname(n4m::correlation_test(
      X[, 1L], d[["target"]], params[["method"]], params[["permutations"]], params[["seed"]])),
    "diagnostics.linear_sum_assignment" = {
      result <- n4m::linear_sum_assignment(X, flag(params[["maximize"]]))
      row_major(cbind(result$rows, result$columns) - 1)
    },
    "diagnostics.energy_distance" = {
      result <- n4m::energy_distance(X, vec(params[["codes"]]), params[["n_groups"]],
                                     params[["permutations"]], params[["seed"]])
      c(row_major(result$energy), row_major(result$mean_distances), result$statistic,
        result$log10_permutation_bound, result$p_value, result$exceedances,
        result$permutations_executed)
    },
    "diagnostics.permdisp" = {
      result <- n4m::permdisp(X, vec(params[["codes"]]), params[["permutations"]], params[["seed"]])
      scale <- 2^result$distance_exponent
      c(result$distances * scale, result$group_mean_distances * scale, result$f,
        result$df_between, result$df_within, length(result$group_mean_distances),
        result$log10_permutation_bound, result$p_value, result$exceedances,
        result$permutations_executed)
    },
    "diagnostics.permanova" = {
      call <- list(X, vec(params[["codes"]]), permutations = params[["permutations"]],
                   seed = params[["seed"]])
      if (identical(params[["scheme"]], "freedman_lane"))
        call$conditions <- matrix(vec(params[["strata"]]), ncol = 1L)
      if (identical(params[["scheme"]], "stratified")) call$strata <- vec(params[["strata"]])
      result <- do.call(n4m::permanova, call)
      dimensions <- if (identical(params[["scheme"]], "freedman_lane"))
        result$reduced_rank else c(result$n_term_levels, result$n_strata)
      c(unlist(result[c("ss_total", "ss_covariates", "ss_term", "ss_residual")]) *
          2^result$ss_exponent,
        result$pseudo_f, result$df_term, result$df_residual, dimensions,
        result$log10_permutation_bound, result$p_value, result$exceedances,
        result$permutations_executed)
    },
    "diagnostics.pca_monitor" = {
      result <- n4m::pca_monitor(X, d[["target_domain"]], params[["max_components"]],
                                 params[["n_folds"]], params[["alpha"]])
      summary <- result$summary
      c(result$eigenvalues, result$reference_t2, result$reference_q, result$monitored_t2,
        result$monitored_q,
        summary[c("t2_limit", "q_limit", "reference_variance", "monitored_variance",
                  "centroid_distance")],
        result$above_counts, result$undetermined_counts, result$effective_components)
    },
    "diagnostics.explain.linear_shap" = {
      groups <- vec(params[["feature_group"]])
      result <- n4m::linear_shap(X, d[["target"]], colMeans(d[["target_domain"]]),
                                 intercept = vec(params[["intercept"]]),
                                 feature_group = if (length(groups)) groups else NULL)
      c(row_major(result$attributions), row_major(result$expected),
        row_major(result$predictions))
    },
    "utilities.sweep" = {
      object <- n4m::n4m_sweep(cv = 4L, ridge_lambdas = vec(params[["ridge_lambdas"]]),
        pls_components = integer(), heads = "ridge", score_only = flag(params[["score_only"]]),
        center_x = FALSE, scale_x = FALSE, center_y = FALSE, scale_y = FALSE)
      result <- n4m::n4m_run(object, X, d[["target"]], fold_ids = vec(params[["fold_ids"]]))
      result$candidate_scores[, 4L]
    },
    "utilities.moments" = {
      target <- d[["target"]]
      if (is.null(params$row_indices)) return(procedure(method, X, target, NULL, params))
      rows <- as.integer(unlist(params$row_indices)) + 1L
      values <- procedure(method, X[rows, , drop = FALSE], target[rows, , drop = FALSE], NULL, list())
      with_operands(values, list(row_indices = rows - 1L))
    },
    procedure(method, X, d[["target"]], d[["target_domain"]], params))
}

preflight_fields <- function(entry, d, params) {
  X <- d[["X"]]
  switch(entry,
    "pca_resolved" = {
      result <- n4m::preflight_pca(X, params[["components"]])
      list(scores = result$scores, loadings = result$loadings,
           eigenvalues = result$eigenvalues, moments = result$full_moments,
           resolution = scalar(result$resolution), unresolved = as.numeric(result$unresolved))
    },
    "repeatability" = {
      result <- n4m::preflight_repeatability(X, d[["groups"]], valid_mask = d[["valid"]] != 0)
      list(sd = result$pooled_sd, icc = result$icc, counts = result$n_complete_groups,
           band_status = result$band_status)
    },
    "summary" = list(summary = unname(n4m::preflight_summary(X[, 1L],
                                                             valid_mask = d[["valid"]] != 0))),
    "neighbors_and_contrast" = {
      result <- n4m::preflight_nearest_neighbors(X, X, params[["neighbors"]],
        query_groups = d[["groups"]], reference_groups = d[["groups"]])
      list(indices = result$indices, distances = result$distances,
           contrast = unname(n4m::preflight_local_contrast(d[["targets"]], result$indices,
             groups = d[["groups"]], categorical = flag(params[["categorical"]]))))
    },
    "noise_proxy" = {
      result <- n4m::preflight_noise_proxy(X, params[["width"]], params[["degree"]],
                                           valid_mask = d[["valid"]] != 0)
      list(noise = result$band_noise, counts = result$band_counts,
           pooled = c(result$pooled, result$gain))
    },
    "grouped_snv" = {
      result <- n4m::preflight_snv(X, groups = d[["groups"]], n_groups = params[["n_groups"]])
      list(normalized = result$matrix, rounding = result$error_bounds)
    },
    "tolerance_pairs" = {
      result <- n4m::preflight_tolerance_pairs(X, params[["tolerance"]], reference = d[["reference"]],
        max_pairs = nrow(X) * nrow(d[["reference"]]), query_groups = d[["q_groups"]],
        reference_groups = d[["r_groups"]])
      list(indices = result$pairs, distances = result$distances,
           counts = c(result$total_pairs, result$candidate_pairs),
           query_flags = as.numeric(result$query_flags),
           reference_flags = as.numeric(result$reference_flags))
    },
    "factor_association" = {
      result <- unlist(n4m::preflight_factor_association(d[["groups"]], X[, 1L],
        categorical = flag(params[["categorical"]]), permutations = params[["permutations"]],
        seed = params[["seed"]]))
      list(statistics = unname(result[1:8]), counts = unname(result[9:10]))
    },
    stop("No R binding route for ", entry, call. = FALSE))
}

# Lists are indexed with [[ ]]: `$` would partially match target to target_domain.
tree_shap_fields <- function(d, params, X) {
  ensemble <- list(tree_offsets = d[["offsets"]], feature = d[["feature"]], threshold = d[["threshold"]],
                   left = d[["left"]], right = d[["right"]], cover = d[["cover"]],
                   value = matrix(d[["value"]], ncol = 1L), base_offset = params[["base"]],
                   tree_scale = params[["scale"]])
  result <- n4m::tree_shap(X, ensemble)
  list(attributions = result$attributions[, , 1L], expected = result$expected[, 1L],
       predictions = result$predictions[, 1L])
}

# ---- Independent base R references -------------------------------------------

reference_packed <- function(method, d, params) {
  X <- d[["X"]]
  switch(method,
    "diagnostics.bh_adjust" = stats::p.adjust(X[, 1L], method = "BH"),
    "diagnostics.holm_adjust" = stats::p.adjust(X[, 1L], method = "holm"),
    "diagnostics.regression_scores" = {
      # The Python profile records unmodified R^2 and a zero exponent field.
      error <- X[, 1L] - d[["target"]]
      c(sqrt(mean(error^2)), mean(abs(error)),
        1 - sum(error^2) / sum((X[, 1L] - mean(X[, 1L]))^2), 0)
    },
    "model_selection.ranking" = {
      test <- stats::friedman.test(X)
      c(colMeans(t(apply(X, 1L, rank))), unname(test$statistic), test$p.value)
    },
    "diagnostics.group_means" = {
      codes <- vec(params[["codes"]])
      counts <- tabulate(codes + 1L, nbins = params[["n_groups"]])
      means <- rowsum(X, factor(codes, levels = seq_len(params[["n_groups"]]) - 1L)) / counts
      row_major(cbind(means, counts))
    },
    "diagnostics.variance_components" = {
      groups <- factor(vec(params[["groups"]]))
      repeats <- unique(as.vector(table(groups)))
      if (length(repeats) != 1L) stop("The R reference covers balanced designs only")
      levels <- nlevels(groups)
      df <- levels * (repeats - 1L)
      out <- t(apply(X, 2L, function(column) {
        means <- tapply(column, groups, mean)
        ssw <- sum((column - means[groups])^2)
        within <- ssw / df
        between <- (repeats * stats::var(as.vector(means)) - within) / repeats
        c(between, within, between / (between + within),
          sqrt(ssw / stats::qchisq(c(0.975, 0.025), df)))
      }))
      row_major(out)
    },
    stop("No independent R reference for ", method, call. = FALSE))
}

# ---- SDK route ------------------------------------------------------------------

sdk_block <- function(block, axis_names) {
  X <- decode(block$x)
  if (is.null(dim(X))) X <- matrix(X, ncol = 1L)
  ids <- vapply(block$sample_ids, identity, character(1))
  dimnames(X) <- list(ids, axis_names(ncol(X)))
  X
}

output_of <- function(result) {
  if (!is.null(result$packed)) list(packed = encode(result$packed)) else
    list(fields = lapply(result$fields, field))
}

run_survival <- function(route, fit_x, fit_y, evaluate_x) {
  node <- route$recipe$pipeline[[1L]]
  reference <- identical(node$role, "reference")
  if (reference) {
    source(file.path(dirname(driver), "qualification_drivers/r_pls_cox_reference.R"), local = TRUE)
    fit_reference <- function(X, y) fit_pls_cox_reference(
      X, y[, 1L], y[, 2L], node$parameters$n_components)
    predict_reference <- predict_pls_cox_reference
  }
  started <- microbenchmark::get_nanotime()
  if (direct) {
    if (reference) {
      prediction <- predict_reference(fit_reference(fit_x, fit_y), evaluate_x)
    } else {
      constructor <- n4m::n4m_constructor(sub("^n4m:", "", node$operator))
      fitted <- n4m::n4m_estimator_fit(do.call(constructor, node$parameters), fit_x, fit_y)
      prediction <- as.numeric(predict(fitted, evaluate_x))
    }
    elapsed_ms <- (microbenchmark::get_nanotime() - started) / 1e6
    return(list(id = route$id, fit_ids = as.list(rownames(fit_x)), evaluate_ids = as.list(rownames(evaluate_x)),
                fields = list(linear_risk = field(prediction)), elapsed_ms = elapsed_ms))
  }
  path <- route$pipeline_source
  if (is.null(path)) {
    path <- tempfile(fileext = ".json")
    on.exit(unlink(path), add = TRUE)
  }
  if (reference) {
    key <- "r.qualification.pls_cox"
    seen <- new.env()
    params <- c(node$parameters, list(
      event_sample_ids = as.list(rownames(fit_x)), events = as.list(fit_y[, 2L])))
    recipe <- list(pipeline = list(list(model = list(class = key, params = params))))
    jsonlite::write_json(recipe, path, auto_unbox = TRUE, digits = NA)
    factory <- function(spec) {
      if (as.integer(spec$n_components) != as.integer(params$n_components) ||
          !identical(unlist(spec$event_sample_ids), unlist(params$event_sample_ids)) ||
          !identical(as.double(unlist(spec$events)), as.double(unlist(params$events)))) {
        stop("The R SDK changed the PLS-Cox recipe parameters", call. = FALSE)
      }
      events <- setNames(as.numeric(unlist(spec$events)), unlist(spec$event_sample_ids))
      nirs4all_controller(name = key, predict = function(state, X) {
        seen$predict_ids <- rownames(X)
        predict_reference(state, X)
      }, fit = function(X, y) {
        ids <- rownames(X)
        if (anyDuplicated(ids) || !setequal(ids, names(events))) {
          stop("Survival events must match the SDK calibration identities", call. = FALSE)
        }
        seen$fit_ids <- ids
        fit_pls_cox_reference(X, y, unname(events[ids]), spec$n_components)
      })
    }
    pipeline <- nirs4all_r_pipeline_from_recipe(path, setNames(list(factory), key))
    fitted <- nirs4all_fit(pipeline, fit_x, fit_y[, 1L])
    entrypoint <- "nirs4all::nirs4all_r_pipeline_from_recipe"
  } else {
    recipe <- list(pipeline = list(list(class = node$operator, params = node$parameters)))
    jsonlite::write_json(recipe, path, auto_unbox = TRUE, digits = NA)
    fitted <- nirs4all_fit_role_recipe(path, fit_x, fit_y)
    entrypoint <- "nirs4all::nirs4all_fit_role_recipe"
  }
  prediction <- as.numeric(nirs4all_predict(fitted, evaluate_x))
  elapsed_ms <- (microbenchmark::get_nanotime() - started) / 1e6
  fit_ids <- if (reference) seen$fit_ids else fitted$fit_sample_ids
  predict_ids <- if (reference) seen$predict_ids else rownames(evaluate_x)
  stopifnot(identical(fit_ids, rownames(fit_x)), identical(predict_ids, rownames(evaluate_x)))
  list(
    id = route$id,
    fields = list(linear_risk = field(prediction)),
    observations = list(
      fit_ids = as.list(fit_ids), fit_feature_names = as.list(colnames(fit_x)),
      fit_x = rows(fit_x), fit_y = rows(fit_y), fitted_state_retained = FALSE,
      predict_ids = as.list(predict_ids), predict_feature_names = as.list(colnames(evaluate_x)),
      predict_x = rows(evaluate_x)
    ),
    runtime = modifyList(runtime, list(elapsed_ms = elapsed_ms, entrypoint = entrypoint,
      sdk_execution = list(recipe_format = "json", recipe_sha256 = digest::digest(file = path, algo = "sha256"))))
  )
}

analysis_fields <- function(entry, data, params) {
  if (identical(entry, "fanova")) {
    result <- n4m::fanova(data$X, data$Y, data$types, data$domain,
                          data$validation_X, data$validation_Y,
                          num_trees = 16L, min_samples_leaf = 1L, max_depth = 8L,
                          seed = params$seed)
    if (!identical(result$state, "ready")) stop("fANOVA did not fit the qualification design", call. = FALSE)
    pairs <- combn(seq_len(ncol(data$X)), 2L)
    diagnostics <- result$diagnostics
    return(list(main_fractions = result$main_effects[, 1L],
                pair_fractions = result$pair_effects[cbind(t(pairs), 1L)],
                informative_trees = scalar(diagnostics$informative_trees),
                total_variance = scalar(diagnostics$mean_tree_variance),
                remaining_fraction = scalar(diagnostics$remainder_fraction),
                validation_rmse = scalar(diagnostics$validation_rmse)))
  }
  result <- n4m::mixed_effects(data$X, data$Y, data$group_matrix, reml = flag(params$reml),
                                max_evaluations = 3000L, tolerance = 1e-10)
  if (!identical(result$state, "ready")) stop("Mixed effects did not fit the qualification design", call. = FALSE)
  c(result[c("beta", "variances", "covariance", "standard_errors")],
    list(log_likelihood = scalar(result$diagnostics$log_likelihood)))
}

run_route <- function(route) {
  node <- route$recipe$pipeline[[1L]]
  dataset <- route$dataset
  auxiliary <- lapply(dataset$auxiliary, decode)
  params <- node$parameters
  axis_names <- function(p) as.character(seq_len(p) - 1L)
  fit_x <- sdk_block(dataset$fit, axis_names)
  if (identical(node$suite, "survival")) {
    return(run_survival(route, fit_x, decode(dataset$fit$y), sdk_block(dataset$evaluate, axis_names)))
  }
  sdk_y <- switch(node$sdk_y,
    target = auxiliary[["target"]],
    fit_y = decode(dataset$fit$y),
    row_index = as.numeric(seq_len(nrow(fit_x)) - 1L),
    stop("Unknown SDK target source", call. = FALSE))
  names(sdk_y) <- rownames(fit_x)
  evaluate <- !is.null(dataset$evaluate)
  reference <- identical(node$role, "reference")
  seen <- new.env()
  compute <- function(X, y, validation_x = NULL) {
    data <- c(list(X = unname(X)), auxiliary)
    if (identical(node$sdk_y, "target")) data$target <- unname(as.numeric(y))
    if (identical(node$sdk_y, "fit_y")) data$Y <- unname(as.numeric(y))
    if (identical(node$suite, "supplemental")) {
      fields <- if (reference) supplemental_reference(node$entry, data, params) else
        supplemental_fields(node$entry, data, params)
      return(list(fields = fields, native_message = attr(fields, "native_message")))
    }
    if (identical(node$suite, "initial")) {
      if (identical(node$entry, "tree_shap")) return(list(fields = tree_shap_fields(
        auxiliary, params, unname(X))))
      if (node$entry %in% c("fanova", "mixed")) {
        if (identical(node$entry, "fanova")) {
          data$validation_X <- unname(validation_x)
          data$validation_Y <- decode(dataset$evaluate$y)
        }
        return(list(fields = analysis_fields(node$entry, data, params)))
      }
      return(list(fields = preflight_fields(node$entry, data, params)))
    }
    list(packed = if (reference) reference_packed(node$entry, data, params) else
      binding_packed(node$entry, data, params))
  }
  if (identical(plan$kind, "standalone")) {
    validation <- if (evaluate) sdk_block(dataset$evaluate, axis_names) else NULL
    observe <- function() {
      if (!evaluate || identical(node$entry, "fanova")) compute(fit_x, sdk_y, validation) else
        compute(validation, sdk_y)
    }
    computed <- observe()
    elapsed_ms <- NULL
    if (isTRUE(route$measure)) {
      runs <- if (is.null(plan$timing_repeats)) 100L else as.integer(plan$timing_repeats)
      started <- microbenchmark::get_nanotime()
      for (iteration in seq_len(runs)) observe()
      elapsed_ms <- (microbenchmark::get_nanotime() - started) / (1e6 * runs)
    }
    return(c(list(id = route$id, fit_ids = as.list(rownames(fit_x)),
                  evaluate_ids = if (evaluate) as.list(rownames(validation)) else NULL,
                  elapsed_ms = elapsed_ms), output_of(computed)))
  }
  controller_args <- list(
    fit = function(X, y) {
      seen$fit_x <- X
      seen$fit_y <- y
      if (!evaluate) seen$result <- compute(X, y)
      list()
    },
    predict = function(state, X) {
      seen$predict_x <- X
      if (identical(node$entry, "fanova")) {
        seen$result <- compute(seen$fit_x, seen$fit_y, X)
        # The controller delivers the validation matrix to a cohort-level diagnostic.
        # Only the named diagnostic fields are published.
        return(rep(as.numeric(seen$result$fields$validation_rmse), nrow(X)))
      }
      seen$result <- compute(X, seen$fit_y)
      as.numeric(seen$result$fields$predictions)
    },
    name = "qualification_diagnostic")
  if (isTRUE(node$allow_missing)) controller_args$allow_missing <- TRUE
  if (isTRUE(node$allow_infinite)) controller_args$allow_infinite <- TRUE
  controller <- do.call(nirs4all_controller, controller_args)
  pipeline_source <- route$pipeline_source
  if (is.null(pipeline_source)) {
    pipeline_source <- tempfile(fileext = ".json")
    on.exit(unlink(pipeline_source), add = TRUE)
  }
  jsonlite::write_json(list(pipeline = list(list(model = list(class = "r.qualification.diagnostic", params = node)))),
                       pipeline_source, auto_unbox = TRUE, digits = NA)
  started <- microbenchmark::get_nanotime()
  refusal <- tryCatch({
    pipeline <- nirs4all_r_pipeline_from_recipe(pipeline_source, list(r.qualification.diagnostic = function(params) {
      if (!identical(params$entry, node$entry) || !identical(params$label, node$label))
        stop("The diagnostic recipe changed its registered operation", call. = FALSE)
      controller
    }))
    fitted <- nirs4all_fit(pipeline, fit_x, sdk_y)
    if (evaluate) {
      predicted <- nirs4all_predict(fitted, sdk_block(dataset$evaluate, axis_names))
      seen$predicted <- as.numeric(predicted)
    }
    NULL
  }, error = function(error) conditionMessage(error))
  elapsed_ms <- (microbenchmark::get_nanotime() - started) / 1e6
  if (!is.null(refusal)) {
    received <- !is.null(seen$fit_x)
    direct <- NULL
    if (!received && !reference && !evaluate) {
      direct <- tryCatch(list(computed = TRUE, output = output_of(compute(fit_x, sdk_y))),
                         error = function(error) list(computed = FALSE,
                                                      message = conditionMessage(error)))
    }
    return(list(id = route$id, refused = refusal,
                observations = list(sdk_called = TRUE, fit_received = received),
                direct_binding_probe = direct,
                runtime = c(runtime, list(elapsed_ms = elapsed_ms))))
  }
  output <- output_of(seen$result)
  observations <- list(
    fit_ids = as.list(rownames(seen$fit_x)), fit_feature_names = as.list(colnames(seen$fit_x)),
    fit_x = rows(seen$fit_x), fit_y = encode(seen$fit_y),
    fitted_state_retained = FALSE, native_message = seen$result$native_message)
  operands <- attr(seen$result$packed, "effective_operands")
  if (!is.null(operands)) observations$effective_operands <- operands
  if (evaluate) observations <- c(observations, list(
    predict_ids = as.list(rownames(seen$predict_x)),
    predict_feature_names = as.list(colnames(seen$predict_x)),
    predict_x = rows(seen$predict_x), sdk_predictions = encode(seen$predicted)))
  c(list(id = route$id, refused = NULL, observations = observations,
         runtime = c(runtime, list(elapsed_ms = elapsed_ms,
           sdk_execution = list(recipe_format = "json",
             recipe_sha256 = digest::digest(file = pipeline_source, algo = "sha256"))))), output)
}

run_multiblock <- function(job) {
  partition <- function(block) {
    X <- do.call(rbind, lapply(block$x, unlist, use.names = FALSE))
    rownames(X) <- unlist(block$sample_ids, use.names = FALSE)
    X
  }
  digest_rows <- function(X) {
    digest::digest(writeBin(as.double(t(X)), raw(), size = 8L, endian = "little"),
                   algo = "sha256", serialize = FALSE)
  }
  recipe <- job$recipe$pipeline[[1L]]
  X <- partition(job$dataset$fit)
  Y <- if (!is.null(job$dataset$fit$y)) as.double(unlist(job$dataset$fit$y)) else NULL
  blocks <- as.integer(unlist(recipe$blocks))
  operation <- recipe$operation
  started <- proc.time()[["elapsed"]]
  if (direct) {
    constructor <- n4m::n4m_constructor(sub("^n4m:", "", recipe$operator))
    fitted <- n4m::n4m_estimator_fit(do.call(constructor, recipe$params), X, Y, blocks = blocks)
    if (identical(operation, "heldout_predict")) {
      query <- partition(job$dataset$evaluate)
      values <- predict(fitted, query)
    } else {
      query <- X
      diagnostic <- switch(operation, block_reconstruction_0 = "block_reconstruction_0",
                           calibration_fitted = "predictions", stop("Unknown multiblock observation", call. = FALSE))
      values <- n4m::n4m_fit_result(fitted)[[diagnostic]]
    }
    entrypoint <- runtime$entrypoint
  } else if (identical(operation, "heldout_predict")) {
    model <- nirs4all_fit_role_recipe(list(pipeline = list(list(class = recipe$operator, params = recipe$params))),
                                     X, Y, fit_inputs = list(blocks = blocks))
    stopifnot(identical(model$fit_sample_ids, rownames(X)))
    query <- partition(job$dataset$evaluate)
    values <- nirs4all_predict(model, query)
    entrypoint <- "nirs4all::nirs4all_fit_role_recipe"
  } else {
    diagnostic <- switch(operation, block_reconstruction_0 = "block_reconstruction_0",
                         calibration_fitted = "predictions", stop("Unknown multiblock observation", call. = FALSE))
    constructor <- n4m::n4m_constructor(sub("^n4m:", "", recipe$operator))
    target <- if (is.null(Y)) seq_len(nrow(X)) else Y
    controller <- nirs4all_controller(
      name = "multiblock-calibration-observation",
      fit = function(x, y) {
        stopifnot(identical(x, X), identical(y, as.double(target)))
        fitted <- n4m::n4m_estimator_fit(do.call(constructor, recipe$params), x,
                                        if (is.null(Y)) NULL else y, blocks = blocks)
        n4m::n4m_fit_result(fitted)[[diagnostic]]
      },
      predict = function(state, x) stop("Only a calibration observation was requested", call. = FALSE))
    values <- nirs4all_fit(nirs4all_pipeline(learner = controller), X, target)$state
    query <- X
    entrypoint <- "nirs4all::nirs4all_fit"
  }
  elapsed_ms <- (proc.time()[["elapsed"]] - started) * 1000
  list(id = job$id, result = field(as.matrix(values)),
       fit_ids = as.list(rownames(X)), output_ids = as.list(rownames(query)),
       fit_x_sha256 = digest_rows(X), output_x_sha256 = digest_rows(query),
       fit_y_sha256 = if (is.null(Y)) NULL else digest_rows(Y),
       entrypoint = entrypoint, elapsed_ms = elapsed_ms)
}

# Public optional-backend entry points: report their state on this library.
optional_backends <- function() {
  set.seed(NULL)
  x <- matrix(c(0, 1, 2, 3, 4, 5, 1, 3, 2, 5, 4, 0), ncol = 2L)
  y <- c(0.1, 0.9, 2.2, 2.8, 4.1, 5.2)
  fanova <- n4m::fanova(x, y, c(0, 0), matrix(c(0, 5, 0, 5), 2L, byrow = TRUE),
                        num_trees = 4L, seed = 1)
  mixed <- n4m::mixed_effects(matrix(1, 6L, 1L), y, c(0, 0, 1, 1, 2, 2), reml = TRUE)
  state <- function(result) list(state = result$state,
                                 reason = if (is.null(result$reason)) NULL else result$reason)
  list("n4m::fanova" = state(fanova), "n4m::mixed_effects" = state(mixed))
}

if (identical(plan$kind, "optional_backends")) {
  cat(jsonlite::toJSON(list(runtime = runtime, optional_backends = optional_backends()),
                       auto_unbox = TRUE, null = "null"))
} else {
  runs <- lapply(plan$routes, if (isTRUE(plan$kind %in% c("multiblock", "multiblock_standalone"))) run_multiblock else run_route)
  # Seventeen significant digits round-trip every double exactly.
  cat(jsonlite::toJSON(list(runtime = runtime, runs = runs), auto_unbox = TRUE,
                       digits = I(17), null = "null"))
}
