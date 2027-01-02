test_that("single crosses and trial means replay the common marker states", {
  i <- 0:15 %/% 4
  j <- 0:15 %% 4
  dose <- function(v) cbind(2 * (v %/% 2), 2 * (v %% 2))
  y <- 0:15 %% 5
  for (hybrid in c(TRUE, FALSE)) {
    if (hybrid) {
      object <- n4m_hybrid_gblup(variance = c(1,2,.5,1))
      factors <- list(mother = LETTERS[i+1], father = letters[j+1])
      x <- cbind(dose(i),dose(j))
      name <- "hybrid"
    } else {
      object <- n4m_two_stage(fixed = ~trial, random = ~vm(genotype,K),
                              stage_variance = c(.6,1), variance = 1)
      factors <- list(genotype = i, trial = j %/% 2, block = j %% 2)
      x <- dose(i)
      name <- "stage"
    }
    fit <- n4m_estimator_fit(object, x, y, factors = factors)
    expected <- 1.875 - 6/17 + hybrid * (4/11 - 10/9)
    check <- function(m) {
      q <- n4m_estimator_query(m, "predict", x)
      expect_equal(q$mean[1], expected, tolerance = 1e-10)
      expect_equal(q$mean, n4m_estimator_query(fit, "predict", x)$mean, tolerance = 1e-10)
    }
    expect_error(n4m_estimator_export(fit))
    check(n4m_estimator_import(n4m_estimator_export(fit, allow_training_rows = TRUE)))
    root <- Sys.getenv("N4M_BREEDING_STATES")
    if (nzchar(root)) {
      path <- file.path(root, paste0(name, ".n4me"))
      check(n4m_estimator_import(readBin(path, "raw", file.size(path))))
    }
  }
  expect_equal(n4m_run(n4m_candidate_rank(cutoff = 1L), matrix(c(1,2,2)),
                       factors = list(id = c("a","c","b")))$selected, c("b","c"))
  x <- rbind(c(1,0,1),c(0,1,1))
  expect_equal(n4m_run(n4m_panel_stability(), x,
                       factors = list(chromosome = rep("a",3)))$mean, 1/3)
  p <- n4m_run(n4m_inbred_parents(), x,
               factors = list(mother = c("a","a"), father = c("b","c")))
  expect_equal(p$ambiguous[,3], rep(1,3))
  p <- n4m_run(n4m_parent_probabilities(), x,
               factors = list(mother = c("a","a"), father = c("b","c")))
  expect_equal(p$probability_0[1,1], 1076355/1793941)
})

test_that("pedigree and single-step relationships need no X", {
  p <- n4m_run(n4m_pedigree(), factors = list(id = c("y","x"), mother = c("x","a"),
                                              father = c("x","b")))
  expect_equal(p$ids, c("y","x","a","b"))
  expect_equal(p$relationship[1,], c(1.5,1,.5,.5))
  A <- p$relationship
  dimnames(A) <- list(p$ids, p$ids)
  G <- matrix(1.2, 1, 1, dimnames = list("x", "x"))
  h <- n4m_run(n4m_single_step(align = FALSE), kernels = list(A = A, G = G))
  expect_equal(diag(h$relationship)[1:2], c(1.69,1.19))
  ainv <- ainverse(data.frame(id = c("y","x"), mother = c("x","a"), father = c("x","b")))
  hinv <- hinverse(ainv, G, align = FALSE)
  place <- match(attr(ainv, "rowNames"), p$ids)
  expect_equal(attr(hinv, "rowNames"), attr(ainv, "rowNames"))
  P <- matrix(0, 4, 4)
  P[hinv[, 1:2]] <- P[hinv[, 2:1]] <- hinv[, 3]
  expect_equal(solve(P), unname(h$relationship)[place, place])
  data <- data.frame(yield = c(3,1,2,5,4,2), id = factor(c("y","x","a","b","y","x")))
  fit <- n4m_mixed_model(yield ~ 1, random = ~vm(id, hinv), data = data,
                         lower = c(1,.5), upper = c(1,.5))
  expect_equal(n4m_fit_result(fit)$solver, "Sparse")
})

test_that("the sparse inverse of a pedigree fits an animal model", {
  ainv <- ainverse(data.frame(id = c("y","x"), mother = c("x","a"), father = c("x",NA)))
  expect_equal(attr(ainv, "rowNames"), c("y","x","a"))
  expect_equal(attr(ainv, "inbreeding"), c(.5,0,0))
  ainv <- ainverse(data.frame(id = c("y","x"), mother = c("x","a"), father = c("x","b")))
  expect_equal(ainv[1:2,], cbind(Row = 1:2, Column = c(1,1), Ainverse = c(2,-2)))
  data <- data.frame(yield = c(3,1,2,5,4,2), id = factor(c("y","x","a","b","y","x")))
  fit <- n4m_mixed_model(yield ~ 1, random = ~vm(id, ainv), data = data,
                         lower = c(1,.5), upper = c(1,.5))
  q <- predict(fit, classify = "id")
  expect_equal(q$levels, c("a","b","x","y"))
  expect_equal(drop(q$mean), c(2.1,4.1,2.3,3.1))
  fit <- n4m_estimator_fit(n4m_mixed_model(random = "vm(id,K)", lower = c(1,.5), upper = c(1,.5)),
    y = data$yield, factors = list(id = data$id), precisions = list(
      K = list(attr(ainv, "rowNames"), cbind(ainv[,1:2] - 1, ainv[,3]))))
  q <- n4m_estimator_query(fit, "predict", classify = "id")
  expect_equal(drop(q$mean), c(2.1,4.1,2.3,3.1))
})

test_that("residuals follow two axes of a field", {
  plots <- expand.grid(row = factor(c(1, 2, 4)), column = factor(1:2))
  plots$yield <- c(3, 1, 2, 5, 4, 2)
  v <- c(2, .5, .25)
  fit <- n4m_mixed_model(yield ~ 1, residual = ~ar1(column):ar1(row), data = plots,
                         lower = v, upper = v)
  out <- n4m_fit_result(fit)
  expect_equal(out$variance_names, paste0("column:row!", c("R", "column!cor", "row!cor")))
  expect_equal(drop(out$blue), 2.7938388625592414, tolerance = 1e-12)
  expect_equal(out$variogram_axes, c("column", "row"))
  expect_equal(dim(out$variogram_lag), c(length(out$variogram_pairs), 2))
  own <- n4m_mixed_model(yield ~ 1, residual = ~dsum(~id(column):ar1(row) | column), data = plots,
                         lower = c(2, .25, 2, .25), upper = c(2, .25, 2, .25))
  expect_length(n4m_fit_result(own)$variance, 4)
})

if (nzchar(Sys.getenv("N4M_BREEDING_STATES"))) {
  test_that("the common slope state retains its grouped variances", {
    path <- file.path(Sys.getenv("N4M_BREEDING_STATES"), "slopes.n4me")
    fit <- n4m_estimator_import(readBin(path, "raw", file.size(path)))
    q <- n4m_estimator_query(fit, "predict", classify = "g")
    expect_equal(q$mean[1], 1.6955042794507595, tolerance = 1e-10)
    expect_equal(q$pev[1], 0.186002274278662, tolerance = 1e-10)
  })
}
