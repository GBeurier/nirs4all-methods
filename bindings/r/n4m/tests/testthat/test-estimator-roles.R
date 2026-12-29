# Generic estimator roles (ABI 2.13, 2.14): R facade and cross-language N4ME states.
fresh_fixture <- Sys.getenv("N4M_ROLE_FIXTURE_R")
source(if (nzchar(fresh_fixture)) fresh_fixture else testthat::test_path("fixture-estimator-roles.R"))

fx <- estimator_roles_fixture
refits <- new.env()
source(testthat::test_path("fixture-estimator-roles-refits.R"), local = refits)
refits <- refits$estimator_role_refits
# Fixture outputs come from Linux x86-64; iterative kernels drift by a few ulps
# on other platforms, so replays compare at 1e-9.
replay_tol <- 1e-9
constructors <- lapply(n4m:::.n4m_method_constructors, get, envir = asNamespace("n4m"))

testthat::test_that("AOM diagnostics preserve UTF-8 names and native candidate IDs", {
  fit <- n4m_estimator_fit(n4m_calibration(), fx$x_train, fx$y_train)
  result <- n4m_fit_result(fit)
  testthat::expect_true("Gaussian \u03c32" %in% result$chain_names)
  testthat::expect_equal(length(result$chain_names), 10)
  testthat::expect_equal(nrow(result$cv_scores),
                         length(result$branches) * length(result$chain_names))
  best <- which(result$cv_scores == min(result$cv_scores), arr.ind = TRUE)[1, "row"] - 1
  testthat::expect_equal(result$selected_chain_index, unname(best %% length(result$chain_names)))
})

hex_to_raw <- function(hex) {
  as.raw(strtoi(substring(hex, seq(1, nchar(hex), 2), seq(2, nchar(hex), 2)), 16L))
}

check_numeric <- function(actual, expected, tolerance, method, operation, label) {
  testthat::expect_equal(actual, expected, tolerance = tolerance, label = label)
  destination <- Sys.getenv("N4M_ROLE_OPERANDS_R")
  if (!nzchar(destination)) return(invisible())
  row_major <- function(x) if (is.matrix(x)) as.vector(t(x)) else as.vector(x)
  a <- row_major(actual)
  e <- row_major(expected)
  delta <- max(c(0, abs(a - e) / (1 + abs(e))))
  testthat::expect_true(is.finite(delta) && delta <= tolerance, info = label)
  # Keep 17 significant digits explicitly; jsonlite can coalesce adjacent doubles.
  decimal <- function(x) sprintf("%.17g", x)
  operand <- list(label = label, samples = length(a), max_scaled_error = decimal(delta),
                  tolerance = decimal(tolerance), actual = as.list(decimal(a)),
                  reference = as.list(decimal(e)))
  record <- list(method_id = method, operation = operation, operand = operand)
  cat(jsonlite::toJSON(record, auto_unbox = TRUE, digits = NA), "\n",
      sep = "", file = destination, append = TRUE)
}

check_classifier <- function(est, case, tolerance, operation) {
  testthat::expect_s3_class(est, "n4m_classifier")
  testthat::expect_equal(n4m_classes(est), case$classes)
  testthat::expect_equal(predict(est, fx$x_test), case$predict_labels)
  decision <- predict(est, fx$x_test, type = "decision")
  check_numeric(unname(decision), case$decision_function, tolerance,
                case$method_id, operation, "decision")
  testthat::expect_identical(colnames(decision), as.character(case$classes))
  if (is.null(case$predict_proba)) {
    testthat::expect_error(predict(est, fx$x_test, type = "prob"), "unsupported")
  } else {
    check_numeric(unname(predict(est, fx$x_test, type = "prob")), case$predict_proba, tolerance,
                  case$method_id, operation, "probabilities")
  }
}

fit_inputs <- function(names) {
  all <- list(feature_groups = fx$feature_groups, blocks = fx$blocks, axis = fx$axis,
              X_target = fx$x_target)
  all[names]
}

testthat::test_that("writer ABI comparison retains checksum and learned state refusals", {
  # This helper validates the historical writer header and its checksum.
  historical <- new.env()
  source(testthat::test_path("fixture-estimator-roles.R"), local = historical)
  cases <- historical$estimator_roles_fixture$cases
  case <- Filter(function(item) item$method_id == "models.regularized.ridge", cases)[[1L]]
  original <- hex_to_raw(case$n4me)
  current <- n4m_estimator_export(n4m_estimator_import(original))
  testthat::expect_true(assert_n4me_reexport_equivalent(original, current))
  # A checksum byte is never ignored before validating the full packet.
  corrupt <- current
  corrupt[[length(corrupt)]] <- as.raw(bitwXor(as.integer(corrupt[[length(corrupt)]]), 1L))
  testthat::expect_error(assert_n4me_reexport_equivalent(original, corrupt))
  testthat::expect_error(n4m_estimator_import(corrupt))
  # A genuinely fitted native state with changed targets must compare unequal.
  other <- n4m_estimator_fit(do.call(constructors[[case$method_id]], case$params),
                             fx$x_train, fx$y_train + 1)
  changed <- n4m_estimator_export(other)
  testthat::expect_s3_class(n4m_estimator_import(changed), "n4m_regressor")
  testthat::expect_error(assert_n4me_reexport_equivalent(original, changed))
  # Recomputing the checksum cannot conceal an unexpected writer ABI.
  foreign <- current
  foreign[13:16] <- writeBin(as.integer(n4m_abi_version()[[2L]] + 1L), raw(), size = 4L, endian = "little")
  foreign[(length(foreign) - 7L):length(foreign)] <- .n4me_fnv(head(foreign, -8L))
  testthat::expect_error(assert_n4me_reexport_equivalent(original, foreign))
})

testthat::test_that("a composite filter with one kernel is that kernel", {
  set.seed(5)
  X <- matrix(stats::rnorm(240), 40, 6)
  X[7, ] <- X[7, ] * 9
  lev <- n4m_estimator_fit(n4m_high_leverage(threshold_multiplier = 1.5), X)
  for (mode in c("any", "all")) {
    comp <- n4m_estimator_fit(
      n4m_composite(mode = mode, with_quality = FALSE, leverage_threshold_multiplier = 1.5), X)
    testthat::expect_identical(n4m_sample_mask(comp, X), n4m_sample_mask(lev, X))
  }
})

testthat::test_that("StandardScale fits population moments on training rows only", {
  train <- cbind(c(1, 2, 4, 7), c(5, 5, 5, 5), c(100, 101, 103, 107))
  heldout <- cbind(c(20, -10), c(5, 8), c(200, -200))
  mean <- colMeans(train)
  scale <- sqrt(colMeans(sweep(train, 2L, mean)^2))
  scale[scale == 0] <- 1
  expected <- sweep(sweep(heldout, 2L, mean), 2L, scale, "/")
  fit <- n4m_estimator_fit(n4m_standard_scale(), train)
  testthat::expect_equal(n4m_estimator_transform(fit, heldout), expected, tolerance = 1e-12)
  state <- n4m_estimator_export(fit)
  replay <- n4m_estimator_import(state)
  testthat::expect_identical(n4m_estimator_transform(replay, heldout),
                              n4m_estimator_transform(fit, heldout))
  testthat::expect_identical(n4m_estimator_export(replay), state)
})

testthat::test_that("the OPLS role is the n4m_fit opls_nipals model", {
  # Same kernel and configuration as n4m_fit(algo = "opls_nipals"):
  # wiring parity, not an independent reference.
  role <- n4m_estimator_fit(n4m_opls(n_components = 3L, scale_x = FALSE, scale_y = FALSE),
                            fx$x_train, fx$y_train)
  direct <- n4m_fit(fx$x_train, fx$y_train, algo = "opls_nipals", n_components = 3L,
                    center_x = TRUE, scale_x = FALSE, center_y = TRUE, scale_y = FALSE)
  testthat::expect_equal(as.numeric(predict(role, fx$x_test)),
                         as.numeric(n4m_predict(direct, fx$x_test)), tolerance = 1e-12)
  state <- n4m_estimator_export(role)
  replay <- n4m_estimator_import(state)
  testthat::expect_s3_class(replay, "n4m_regressor")
  testthat::expect_identical(predict(replay, fx$x_test), predict(role, fx$x_test))
  testthat::expect_identical(n4m_estimator_export(replay), state)
})

testthat::test_that("RaggedSummary matches independent population statistics", {
  packed <- matrix(c(1, 2, 3, 4, 6, 8), nrow = 3L, byrow = TRUE)
  procedure <- n4m_ragged_summary(offsets = c(0L, 2L, 3L),
                                 time_coordinates = c(0, 0.25, 0))
  actual <- n4m_run(procedure, packed)$features
  expected <- matrix(c(2, 1, 1, 3, 3, 1, 2, 4, 2, 0.25, 1,
                       6, 0, 6, 6, 8, 0, 8, 8, 1, 0, 1),
                     nrow = 2L, byrow = TRUE)
  testthat::expect_equal(unname(actual), expected, tolerance = 1e-12)
})

for (case in fx$cases) {
  local({
    case <- case
    testthat::test_that(paste("Python N4ME state predicts identically in R:", case$method_id), {
      testthat::skip_if(is.null(case$n4me), "train-only filter without a serializable state")
      bytes <- hex_to_raw(case$n4me)
      est <- n4m_estimator_import(bytes)
      testthat::expect_equal(inherits(est, "n4m_regressor"), !is.null(case[["predict"]]))
      if (!is.null(case[["predict"]])) {
        check_numeric(predict(est, fx$x_test), case[["predict"]], replay_tol,
                      case$method_id, "replay", "prediction")
      }
      if (!is.null(case$selected_indices)) {
        testthat::expect_s3_class(est, "n4m_selector")
        testthat::expect_equal(n4m_selected_indices(est), case$selected_indices + 1)
      }
      if (!is.null(case$transform)) {
        check_numeric(n4m_estimator_transform(est, fx$x_test), case$transform, replay_tol,
                      case$method_id, "replay", "transform")
      } else {
        testthat::expect_false(inherits(est, "n4m_transformer"))
      }
      if (!is.null(case$classes)) check_classifier(est, case, replay_tol, "replay")
      if (!is.null(case$mask)) {
        check_numeric(as.numeric(n4m_sample_mask(est, fx$x_test, fx$y_test)), case$mask, 0,
                      case$method_id, "replay", "mask")
      }
      # Training rows leave only with the explicit opt-in.
      if (n4m_contains_training_rows(est)) {
        testthat::expect_error(n4m_estimator_export(est), "training rows")
      }
      reexported <- n4m_estimator_export(est, allow_training_rows = TRUE)
      if (nzchar(fresh_fixture)) {
        testthat::expect_identical(reexported, bytes)
      } else {
        writer <- if (is.null(case$writer_abi)) c(2L, 15L, 0L) else case$writer_abi
        testthat::expect_true(assert_n4me_reexport_equivalent(bytes, reexported, writer))
      }
    })

    testthat::test_that(paste("R fit reproduces the Python fit:", case$method_id), {
      control <- if (!nzchar(fresh_fixture)) refits[[case$method_id]]
      # A refit control replaces the stored outputs whose fresh fit changed.
      fresh <- case
      for (field in c("mask", "predict_labels", "decision_function", "selected_indices", "transform")) {
        if (!is.null(control[[field]])) fresh[[field]] <- control[[field]]
      }
      params <- if (is.null(control$params)) case$params else control$params
      train <- if (is.null(control$x_train)) fx$x_train else control$x_train
      evaluate <- if (is.null(control$x_test)) fx$x_test else control$x_test
      spec <- do.call(constructors[[case$method_id]], params)
      target <- if (!is.null(control$y_train)) control$y_train else
        if (!is.null(case[["y"]])) fx[[case[["y"]]]] else
          if (is.null(case$classes)) fx$y_train else fx$labels_train
      fitted <- do.call(n4m_estimator_fit, c(list(spec, train, target), fit_inputs(case$fit_inputs)))
      if (!is.null(fresh$mask)) {
        check_numeric(as.numeric(n4m_sample_mask(fitted, fx$x_test, fx$y_test)), fresh$mask, 0,
                      case$method_id, "fit", "mask")
      }
      if (is.null(case$n4me)) return(invisible())
      path <- tempfile(fileext = ".rds")
      saveRDS(fitted, path)
      restored <- readRDS(path)
      if (!is.null(case[["predict"]])) {
        expected <- if (is.null(control[["predict"]])) case[["predict"]] else control[["predict"]]
        if (!nzchar(fresh_fixture) && identical(case$method_id, "models.multiblock.mb_pls")) {
          # case$predict is the LEGACY historical MBPLS expectation (kept for the
          # old N4ME replay above). A fresh generic fit is the canonical
          # scale_x = 0 configuration, whose same-engine reference is the public
          # n4m_affine_fit('mb_pls', ...) (center_x = 1, scale_x = 0, NIPALS).
          # Same-kernel interoperability, not an independent oracle.
          reference <- n4m_affine_fit("mb_pls", fx$x_train, fx$y_train,
            n_components = if (is.null(case$params$n_components)) 2L else case$params$n_components,
            params = list(block_sizes = fx$blocks))
          expected <- predict(reference, fx$x_test)
        }
        check_numeric(predict(fitted, evaluate), expected, 1e-9,
                      case$method_id, "fit", "prediction")
        testthat::expect_identical(predict(restored, evaluate), predict(fitted, evaluate))
      }
      if (!is.null(fresh$selected_indices)) {
        testthat::expect_equal(n4m_selected_indices(fitted), fresh$selected_indices + 1)
        testthat::expect_identical(n4m_selected_indices(restored), n4m_selected_indices(fitted))
      }
      if (!is.null(fresh$transform)) {
        check_numeric(n4m_estimator_transform(fitted, fx$x_test), fresh$transform, 1e-9,
                      case$method_id, "fit", "transform")
      }
      if (!is.null(case$classes)) {
        check_classifier(fitted, fresh, 1e-9, "fit")
        testthat::expect_identical(predict(restored, fx$x_test, type = "decision"),
                                   predict(fitted, fx$x_test, type = "decision"))
      }
    })
  })
}

# These states of an earlier release hold defaults that changed in 1.11.
testthat::test_that("a pipeline of an earlier release keeps its former defaults in a new fit", {
  testthat::skip_if(nzchar(fresh_fixture), "states of the present version")
  for (id in c("aom_pop.aom_pls", "aom_pop.aom_pls_superblock", "models.local.lw_pls",
               "models.ensembles.random_subspace_pls")) {
    case <- Filter(function(case) case$method_id == id, fx$cases)[[1L]]
    steps <- list(list(method_id = id, params = case$params))
    check <- function(object) {
      fitted <- n4m_estimator_fit(object, fx$x_train, fx$y_train)
      testthat::expect_equal(predict(fitted, fx$x_test), case[["predict"]], tolerance = 1e-9)
      fitted
    }
    imported <- n4m_role_pipeline_import(steps, list(hex_to_raw(case$n4me)))
    again <- check(imported)
    testthat::expect_identical(again$steps, imported$steps)
    # As readRDS() gives an object of 1.10: the steps of the user and no mark of the release.
    saved <- imported
    saved$steps <- n4m_role_pipeline(steps)$steps
    saved$state <- list2env(as.list(imported$state))
    saved$state$release <- NULL
    path <- tempfile(fileext = ".rds")
    saveRDS(saved, path)
    testthat::expect_identical(check(readRDS(path))$steps, imported$steps)
  }
  robust <- Filter(function(case) case$method_id == "models.regularized.robust_pls", fx$cases)[[1L]]
  # This state is older than 1.10, which did not scale and changed the fit: compare with the explicit values.
  given <- list(scale_x = TRUE, scale_y = TRUE)
  former <- list(huber_k = 1.345, max_irls_iter = 5, preset = "chemometrics_1_4_4")
  fit <- function(object) predict(n4m_estimator_fit(object, fx$x_train, fx$y_train), fx$x_test)
  expected <- fit(do.call(n4m_robust_pls, c(given, former)))
  imported <- n4m_role_pipeline_import(list(list(method_id = robust$method_id, params = given)),
                                       list(hex_to_raw(robust$n4me)))
  testthat::expect_identical(imported$steps[[1L]]$params[names(former)], former)
  testthat::expect_identical(fit(imported), expected)
  # A single model of 1.10 has its former defaults, but not the parameters added since.
  model <- n4m_robust_pls(huber_k = 1.345, max_irls_iter = 5L, scale_x = TRUE, scale_y = TRUE)
  model$params[c("centring", "preset")] <- NULL
  testthat::expect_identical(fit(model), expected)
})

testthat::test_that("a pipeline of the present release keeps its steps", {
  for (step in list("models.regularized.robust_pls", "aom_pop.aom_pls",
                    list(method_id = "models.regularized.robust_pls",
                         params = list(preset = "chemometrics_1_4_4_l1m")))) {
    fitted <- n4m_estimator_fit(n4m_role_pipeline(list(step)), fx$x_train, fx$y_train)
    back <- n4m_role_pipeline_import(list(step), n4m_role_pipeline_export(fitted))
    testthat::expect_identical(back$steps, fitted$steps)
  }
})

testthat::test_that("roles and inputs are enforced natively", {
  est <- n4m_estimator_fit(n4m_cppls(), fx$x_train, fx$y_train)
  testthat::expect_error(n4m_estimator_transform(est, fx$x_test))
  testthat::expect_error(n4m_estimator_fit(n4m_group_sparse_pls(), fx$x_train, fx$y_train),
                         "feature_groups")
  testthat::expect_error(n4m_estimator_fit(n4m_cppls(), fx$x_train, fx$y_train,
                                           groups = rep(1, nrow(fx$x_train))),
                         "not used")
  testthat::expect_error(n4m_estimator_fit(n4m_pls_regression(solver = "bogus"),
                                           fx$x_train, fx$y_train), "solver")
  testthat::expect_error(n4m_estimator_fit(n4m_tensor_pls(), fx$x_train, fx$y_train),
                         "mode_j")
})

testthat::test_that("classifiers encode factor and character labels", {
  names <- c("high", "low", "mid")[fx$labels_train / 10]
  est <- n4m_estimator_fit(n4m_pls_qda(), fx$x_train, names)
  testthat::expect_identical(n4m_classes(est), c("high", "low", "mid"))
  pred <- predict(est, fx$x_test)
  testthat::expect_s3_class(pred, "factor")
  testthat::expect_identical(levels(pred), c("high", "low", "mid"))
  by_factor <- n4m_estimator_fit(n4m_pls_qda(), fx$x_train, factor(names))
  testthat::expect_identical(predict(by_factor, fx$x_test), pred)
  proba <- predict(est, fx$x_test, type = "prob")
  testthat::expect_identical(colnames(proba), c("high", "low", "mid"))
  testthat::expect_equal(unname(rowSums(proba)), rep(1, nrow(fx$x_test)), tolerance = 1e-12)
  testthat::expect_identical(as.character(pred), colnames(proba)[max.col(proba, "first")])
  testthat::expect_error(n4m_estimator_fit(n4m_pls_lda(), fx$x_train), "labels")
})

for (case in fx$procedures) {
  local({
    case <- case
    testthat::test_that(paste("R procedure reproduces the Python run:", case$method_id), {
      spec <- do.call(constructors[[case$method_id]], case$params)
      testthat::expect_false(inherits(spec, "n4m_estimator"))
      X <- fx[[case[["x"]]]]
      target <- if (is.null(case$y)) "y_train" else case$y
      y <- if ("y" %in% case$inputs) fx[[target]]
      groups <- if ("groups" %in% case$inputs) fx$groups
      axis <- if ("axis" %in% case$inputs) fx$axis
      if (!is.null(case$folds)) {
        folds <- n4m_split(spec, X, y, groups)
        testthat::expect_length(folds, length(case$folds))
        for (i in seq_along(folds)) {
          check_numeric(folds[[i]]$train - 1, case$folds[[i]][[1L]], 0,
                        case$method_id, "run", paste("fold", i, "train"))
          check_numeric(folds[[i]]$test - 1, case$folds[[i]][[2L]], 0,
                        case$method_id, "run", paste("fold", i, "test"))
        }
      }
      if (!is.null(case[["Y"]])) {
        out <- n4m_augment(spec, X, y, axis = axis)
        check_numeric(out$X, case[["X"]], replay_tol, case$method_id, "run", "augmented X")
        check_numeric(out$Y, case[["Y"]], replay_tol, case$method_id, "run", "augmented Y")
      } else if (!is.null(case[["X"]])) {
        check_numeric(n4m_augment(spec, X, axis = axis), case[["X"]], replay_tol,
                      case$method_id, "run", "augmented X")
      }
      if (!is.null(case$outputs)) {
        args <- list(spec, X, y)
        if ("X_target" %in% case$inputs) args$X_target <- fx$x_target
        if ("fold_ids" %in% case$inputs) args$fold_ids <- fx$fold_ids
        if ("groups" %in% case$inputs) args$groups <- groups
        if ("labels" %in% case$inputs) args$labels <- case$labels
        out <- do.call(n4m_run, args)
        testthat::expect_setequal(names(out), names(case$outputs))
        for (name in names(case$outputs)) {
          expected <- case$outputs[[name]]
          actual <- unname(out[[name]])
          mask <- case$nan_masks[[name]]
          if (!is.null(mask)) {
            check_numeric(is.nan(actual) * 1, mask, 0, case$method_id, "run", paste(name, "NaN mask"))
            actual <- actual[mask == 0]
            expected <- expected[mask == 0]
          }
          if (is.character(expected)) {
            testthat::expect_identical(actual, expected)
          } else if (length(expected) == 0L) {
            testthat::expect_length(actual, 0L)
          } else {
            check_numeric(actual, expected, 1e-9, case$method_id, "run", name)
          }
        }
      }
    })
  })
}

testthat::test_that("the native manifest and constructor lookup cover every method", {
  testthat::skip_if_not_installed("jsonlite")
  manifest <- jsonlite::fromJSON(n4m_manifest_json(), simplifyVector = FALSE)
  ids <- vapply(manifest$methods, `[[`, "", "method_id")
  roles <- n4m:::.n4m_method_roles
  testthat::expect_identical(manifest$abi, paste(n4m_abi_version(), collapse = "."))
  testthat::expect_length(ids, length(constructors))
  testthat::expect_setequal(ids, names(constructors))
  testthat::expect_setequal(ids, names(roles))
  for (method in manifest$methods) {
    id <- method$method_id
    testthat::expect_identical(roles[[id]], unlist(method$roles, use.names = FALSE))
    testthat::expect_identical(n4m_constructor(id), constructors[[id]])
  }
  testthat::expect_error(n4m_constructor("models.pls.missing"), "no n4m role class")
})

testthat::test_that("the manifest exports conditional input requirements", {
  testthat::skip_if_not_installed("jsonlite")
  manifest <- jsonlite::fromJSON(n4m_manifest_json(), simplifyVector = FALSE)
  ids <- vapply(manifest$methods, `[[`, "", "method_id")
  epo <- manifest$methods[[match("preprocessing.orthogonalization.epo", ids)]]
  testthat::expect_identical(epo$inputs$y, "optional")
  testthat::expect_identical(
    epo$required_when,
    list(list(input = "y", parameter = "differences", values = list("regression", "design")),
         list(input = "groups", parameter = "differences", values = list("groups"))))
  transfer <- manifest$methods[[match("utilities.transfer_metrics", ids)]]
  testthat::expect_length(transfer$target_domain_alignment, 2L)
  temp <- manifest$methods[[match("augmentation.environmental.temperature", ids)]]
  testthat::expect_identical(temp$axis_unit_required, "nm")
  rosa <- manifest$methods[[match("models.multiblock.rosa", ids)]]
  testthat::expect_identical(rosa$selection_outputs, list("selected_block_per_component"))

  # The core applies the rule: regression mode needs y, groups mode does not.
  set.seed(3)
  X <- matrix(stats::rnorm(72), 12, 6)
  testthat::expect_error(n4m_estimator_fit(n4m_epo(), X), "missing required fit input 'y'")
  fitted <- n4m_estimator_fit(n4m_epo(differences = "groups"), X, groups = rep(1:3, 4))
  testthat::expect_identical(dim(n4m_estimator_transform(fitted, X)), dim(X))
})

testthat::test_that("crop exposes zero-based input positions", {
  fit <- n4m_estimator_fit(n4m_crop(start = 1L, end = 3L), fx$x_train)
  testthat::expect_equal(as.numeric(n4m_fit_result(fit)$axis_positions), c(1, 2))
})

testthat::test_that("native AOM campaigns use explicit banks", {
  fx <- estimator_roles_fixture
  bank <- list(chain_offsets = 0:2, op_kinds = c(0, 7), param_offsets = c(0, 0, 1), chain_params = 1)
  for (model in list(do.call(n4m_aom_chain_screen_refit, bank),
                     do.call(n4m_aom_staged_chain_campaign, c(bank, list(stage_offsets = 0:2))))) {
    fit <- n4m_estimator_fit(model, fx$x_train, fx$y_train)
    testthat::expect_equal(NROW(predict(fit, fx$x_test)), nrow(fx$x_test))
  }
})

testthat::test_that("the column scalers give their input back", {
  # The last column is constant: it comes back to its constant.
  X <- cbind(c(1, 2, 4, 3), c(200, 400, 100, 50), 5)
  for (scaler in list(n4m_standard_scale(), n4m_simple_scale(), n4m_normalize(), n4m_baseline())) {
    fit <- n4m_estimator_fit(scaler, X)
    for (fitted in list(fit, n4m_estimator_import(n4m_estimator_export(fit)))) {
      back <- n4m_estimator_inverse_transform(fitted, n4m_estimator_transform(fitted, X))
      testthat::expect_equal(unname(back), X, tolerance = 1e-13)
    }
  }
  snv <- n4m_estimator_fit(n4m_snv(), X)
  testthat::expect_error(n4m_estimator_inverse_transform(snv, X), "not part of this method")
})

testthat::test_that("a method tells its number of columns before a fit", {
  testthat::expect_equal(n4m_output_columns(n4m_snv(), 80), list(form = "exact", columns = 80))
  testthat::expect_equal(n4m_output_columns(n4m_crop(start = 2L, end = 12L), 80)$columns, 10)
  testthat::expect_equal(n4m_output_columns(n4m_gaussian_noise(), 80)$columns, 80)
  testthat::expect_equal(n4m_output_columns(n4m_kbins_discretizer(encode = "onehot", n_bins = 4L), 5),
                         list(form = "at_most", columns = 20))
  testthat::expect_equal(n4m_output_columns(n4m_ridge(), 80), list(form = "unknown", columns = NULL))
  testthat::expect_error(n4m_output_columns(n4m_pls_regression(n_components = 50L), 20),
                         "n_components upper bound is 20; got 50")
})
