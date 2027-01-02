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
