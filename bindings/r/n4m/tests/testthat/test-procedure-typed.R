# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
# n4m_run_typed(): every native output with its kind, R type and shape;
# n4m_run() keeps its double-only shape.

typed_x <- function(rows, cols, seed) {
  set.seed(seed)
  matrix(stats::rnorm(rows * cols), rows, cols)
}

bits <- function(x) writeBin(as.double(x), raw(), size = 8L, endian = "little")

testthat::test_that("typed outputs keep kind, type, shape and bits", {
  X <- typed_x(26L, 7L, 11L)
  procedure <- n4m::n4m_hotelling_t2(n_components = 2L, alpha = 0.05)
  typed <- n4m::n4m_run_typed(procedure, X)
  plain <- n4m::n4m_run(procedure, X)
  testthat::expect_s3_class(typed, "n4m_procedure_result")
  testthat::expect_identical(names(typed), names(plain))
  testthat::expect_identical(unname(vapply(typed, `[[`, "", "name")), names(plain))
  kinds <- vapply(typed, `[[`, "", "kind")
  testthat::expect_identical(unname(kinds), c("scalar", "double_matrix", "scalar"))
  testthat::expect_identical(names(typed$t2), c("name", "kind", "value"))
  t2 <- typed$t2$value
  testthat::expect_true(is.matrix(t2) && is.double(t2))
  testthat::expect_identical(dim(t2), c(1L, 26L))  # native shape: one row of 26
  testthat::expect_identical(bits(t2), bits(plain$t2))
  for (name in c("n_components_used", "ucl")) {
    value <- typed[[name]]$value
    testthat::expect_true(is.double(value) && length(value) == 1L && is.null(dim(value)))
    testthat::expect_identical(bits(value), bits(plain[[name]]))
  }
})

testthat::test_that("int32 outputs are R integers equal to the double transport", {
  X <- typed_x(40L, 4L, 3L)
  procedure <- n4m::n4m_local_density(mode = "training", n_neighbors = 7L)
  typed <- n4m::n4m_run_typed(procedure, X)
  plain <- n4m::n4m_run(procedure, X)
  testthat::expect_identical(names(typed), names(plain))
  for (entry in typed) {
    if (entry$kind == "int_vector") {
      testthat::expect_type(entry$value, "integer")
      testthat::expect_null(dim(entry$value))
      testthat::expect_identical(as.double(entry$value), plain[[entry$name]])
    } else if (entry$kind == "scalar") {
      testthat::expect_null(dim(entry$value))
      testthat::expect_identical(bits(entry$value), bits(plain[[entry$name]]))
    } else {
      testthat::expect_identical(entry$kind, "double_matrix")
      testthat::expect_identical(dim(entry$value), dim(plain[[entry$name]]))
      testthat::expect_identical(bits(entry$value), bits(plain[[entry$name]]))
    }
  }
})

testthat::test_that("int64 outputs are their exact decimal text", {
  X <- typed_x(4L, 4L, 5L)
  X[2L, 1L] <- NA_real_
  X[3L, 1L] <- Inf
  X[4L, 3L] <- NaN
  probabilities <- c(0.1, 0.5, 0.9)
  procedure <- n4m::n4m_finite_column_quantiles(probabilities = probabilities)
  typed <- n4m::n4m_run_typed(procedure, X)
  plain <- n4m::n4m_run(procedure, X)
  counts <- typed$finite_counts
  testthat::expect_identical(counts$kind, "int64_vector")
  testthat::expect_identical(counts$value, as.character(colSums(is.finite(X))))
  testthat::expect_identical(counts$value, sprintf("%.0f", plain$finite_counts))
  quantiles <- typed$quantiles$value
  testthat::expect_identical(dim(quantiles), c(3L, 4L))
  testthat::expect_identical(bits(quantiles), bits(plain$quantiles))
  one <- n4m::n4m_run_typed(n4m::n4m_finite_column_quantiles(probabilities = 0.5), X)
  testthat::expect_identical(dim(one$quantiles$value), c(1L, 4L))
})

testthat::test_that("typed parameters need the R storage of their native type", {
  X <- typed_x(26L, 7L, 11L)
  # The double transport coerces, as before; the typed route refuses.
  coerced <- n4m::n4m_run(n4m::n4m_hotelling_t2(n_components = "2"), X)
  exact <- n4m::n4m_run_typed(n4m::n4m_hotelling_t2(n_components = 2), X)
  testthat::expect_identical(bits(exact$t2$value), bits(coerced$t2))
  testthat::expect_error(n4m::n4m_run_typed(n4m::n4m_hotelling_t2(n_components = "2"), X),
                         "invalid value for parameter 'n_components'")
  testthat::expect_error(n4m::n4m_run_typed(n4m::n4m_hotelling_t2(n_components = TRUE), X),
                         "invalid value for parameter 'n_components'")
  testthat::expect_error(n4m::n4m_run_typed(n4m::n4m_hotelling_t2(n_components = 2.5), X),
                         "invalid value for parameter 'n_components'")
  testthat::expect_error(n4m::n4m_run_typed(n4m::n4m_hotelling_t2(n_components = NA_integer_), X),
                         "invalid value for parameter 'n_components'")
  testthat::expect_error(n4m::n4m_run_typed(n4m::n4m_local_density(mode = 1), typed_x(40L, 4L, 3L)),
                         "invalid value for parameter 'mode'")
  testthat::expect_error(n4m::n4m_run_typed(n4m::n4m_snv(), X))
})

testthat::test_that("the loaded library states its git revision", {
  revision <- n4m::n4m_git_revision()
  testthat::expect_type(revision, "character")
  testthat::expect_length(revision, 1L)
})
