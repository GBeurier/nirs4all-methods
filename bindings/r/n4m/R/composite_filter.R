# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later

composite_filter <- function(train, probe, filters, mode = "any") {
  mode_id <- match(mode, c("any", "all"))
  if (length(mode_id) != 1L || is.na(mode_id) || !is.list(filters) ||
      !is.matrix(train) || !is.numeric(train) || is.complex(train) ||
      !is.matrix(probe) || !is.numeric(probe) || is.complex(probe)) {
    stop("Expected real matrices, a list of filters, and any or all mode", call. = FALSE)
  }
  scalar <- function(value) {
    if (!is.numeric(value) || is.complex(value) || length(value) != 1L || !is.finite(value)) {
      stop("Filter thresholds must be finite numeric scalars", call. = FALSE)
    }
    as.double(value)
  }
  flag <- function(value) {
    if (!is.logical(value) || length(value) != 1L || is.na(value)) {
      stop("Expected a logical filter option", call. = FALSE)
    }
    as.double(value)
  }
  bound <- function(value) if (is.null(value)) c(0, 0) else c(1, scalar(value))
  packed <- vapply(filters, function(spec) {
    if (!is.list(spec) || is.null(names(spec)) || anyDuplicated(names(spec))) {
      stop("Each filter must have named options", call. = FALSE)
    }
    if (identical(spec$kind, "leverage")) {
      defaults <- list(kind = "leverage", method = "hat", threshold_multiplier = 2,
                       absolute_threshold = NULL, n_components = 0, center = TRUE)
    } else if (identical(spec$kind, "quality")) {
      defaults <- list(kind = "quality", max_nan_ratio = .1, max_zero_ratio = .5,
                       min_variance = 1e-8, max_value = NULL, min_value = NULL, check_inf = TRUE)
    } else {
      stop("Expected a leverage or quality filter", call. = FALSE)
    }
    if (any(!names(spec) %in% names(defaults))) stop("Unknown filter option", call. = FALSE)
    opts <- utils::modifyList(defaults, spec, keep.null = TRUE)
    if (opts$kind == "leverage") {
      method <- match(opts$method, c("hat", "pca"))
      components <- scalar(opts$n_components)
      if (length(method) != 1L || is.na(method) || components != trunc(components) ||
          components < -2147483648 || components > 2147483647) {
        stop("Invalid leverage method or component count", call. = FALSE)
      }
      return(c(0, method - 1L, scalar(opts$threshold_multiplier), bound(opts$absolute_threshold),
               components, flag(opts$center), 0, 0))
    }
    c(1, scalar(opts$max_nan_ratio), scalar(opts$max_zero_ratio), scalar(opts$min_variance),
      bound(opts$max_value), bound(opts$min_value), flag(opts$check_inf))
  }, numeric(9L))
  storage.mode(train) <- "double"
  storage.mode(probe) <- "double"
  # The legacy native filter entry points require contiguous row-major views.
  .Call(r_n4m_composite_filter, t(train), t(probe), packed, mode_id - 1L)
}
