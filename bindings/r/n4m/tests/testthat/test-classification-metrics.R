# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later

testthat::test_that("classification metrics follow the base R confusion table", {
  top <- 2^53 - 1
  truth <- c(3, 10, 3, 3, top, 3, 10, 3, 10, 3)
  predicted <- c(3, 10, 3, 10, 10, 7, 10, 3, 3, 3)
  labels <- sort(unique(c(truth, predicted)))
  rank_code <- function(codes) factor(match(codes, labels), levels = seq_along(labels))
  counts <- table(rank_code(truth), rank_code(predicted))
  support <- rowSums(counts)
  predicted_count <- colSums(counts)
  correct <- diag(counts)
  recall <- ifelse(support > 0, correct / support, 0)
  n <- length(truth)
  agreement <- sum(correct) / n
  chance <- sum(support * predicted_count) / n^2
  expected <- c(
    accuracy = agreement,
    balanced_accuracy = mean(recall[support > 0]),
    recall_macro = mean(recall),
    cohen_kappa = (agreement - chance) / (1 - chance),
    matthews_corrcoef = (agreement - chance) /
      sqrt((1 - sum((support / n)^2)) * (1 - sum((predicted_count / n)^2)))
  )

  testthat::expect_identical(labels, c(3, 7, 10, top))
  testthat::expect_equal(as.numeric(support), c(6, 0, 3, 1))
  testthat::expect_equal(as.numeric(predicted_count), c(5, 1, 4, 0))
  procedure <- n4m::n4m_classification_metrics()
  actual <- n4m::n4m_run_typed(procedure, matrix(predicted, ncol = 1L), truth)
  testthat::expect_length(actual, 17)
  for (metric in names(expected)) {
    testthat::expect_identical(actual[[metric]]$kind, "scalar")
    testthat::expect_equal(actual[[metric]]$value, expected[[metric]], tolerance = 1e-14)
  }
  testthat::expect_gt(actual$balanced_accuracy$value, actual$recall_macro$value)
  testthat::expect_true(is.nan(actual$specificity_binary$value))

  predicted[1] <- 3.25
  testthat::expect_error(n4m::n4m_run(procedure, matrix(predicted, ncol = 1L), truth),
                         "class codes")
})

testthat::test_that("binary scores and probabilities preserve ties and an undefined AUC", {
  truth <- c(0, 1, 0, 1, 0, 1)
  probabilities <- c(0, 0.5, 0.5, 1, 0.75, 0)
  differences <- outer(probabilities[truth == 1], probabilities[truth == 0], "-")
  expected_auc <- mean((differences > 0) + 0.5 * (differences == 0))
  observed <- ifelse(truth == 1, probabilities, 1 - probabilities)
  expected_loss <- -mean(log(pmin(1 - .Machine$double.eps, pmax(.Machine$double.eps, observed))))

  raw <- n4m::n4m_classification_metrics(prediction_kind = "binary_scores")
  raw_result <- n4m::n4m_run_typed(raw, matrix(8 * probabilities - 3, ncol = 1L), truth)
  testthat::expect_identical(names(raw_result), "roc_auc")
  testthat::expect_equal(raw_result$roc_auc$value, expected_auc, tolerance = 1e-14)
  probability <- n4m::n4m_classification_metrics(prediction_kind = "probabilities")
  X <- matrix(probabilities, ncol = 1L)
  scores <- n4m::n4m_run_typed(probability, X, truth)
  testthat::expect_equal(scores$roc_auc$value, expected_auc, tolerance = 1e-14)
  testthat::expect_equal(scores$log_loss$value, expected_loss, tolerance = 1e-14)
  undefined <- n4m::n4m_run_typed(probability, X, rep(0, length(truth)))
  testthat::expect_identical(undefined$roc_auc$kind, "scalar")
  testthat::expect_true(is.nan(undefined$roc_auc$value))
  testthat::expect_true(is.finite(undefined$log_loss$value))
})
