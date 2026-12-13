# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
# Stock published diagnostic calls; JSON transports numeric inputs and outputs.
args <- commandArgs(trailingOnly = TRUE)
request <- jsonlite::fromJSON(file("stdin"))
if (utils::packageDescription(args[[1L]], fields = "Version") != args[[2L]]) {
    stop("Published reference package version differs from the declared pin")
}
X <- request$x
p <- request$params

result <- switch(request$method,
    "diagnostics.cluster_jaccard_matrix" = {
        list(jaccard_scores = unname(OTclust::jaccard(p$labels_a + 1L, p$labels_b + 1L)))
    },
    "utilities.sweep" = {
        # Both solvers standardize training predictors by population SD.
        fit <- plsdof::ridge.cv(X, as.numeric(request$target), lambda = p$ridge_lambdas,
                               groups = p$fold_ids, k = length(unique(p$fold_ids)),
                               compute.jackknife = FALSE)
        list(ridge_heldout_rmse = as.list(unname(sqrt(fit$cv.error))))
    },
    "diagnostics.energy_distance" = {
        x <- X[order(p$codes), , drop = FALSE]
        sizes <- tabulate(p$codes + 1L, p$n_groups)
        statistic <- energy::eqdist.e(x, sizes, method = "original")
        permutations <- if (length(request$permutations)) {
            apply(request$permutations, 1L, function(ix) {
                energy::ksample.e(X, sizes, method = "original", ix = ix)
            })
        } else numeric()
        weighted_distances <- as.matrix(energy::edist(x, sizes, method = "cluster"))
        list(statistic = statistic, weighted_distances = weighted_distances,
             permutation_statistics = unname(as.list(permutations)))
    },
    "diagnostics.model_selection" = {
        summaries <- data.frame(RMSE = rowMeans(X), RMSESD = apply(X, 1L, stats::sd))
        list(one_se_n_components = caret::oneSE(summaries, "RMSE", ncol(X), FALSE))
    },
    "diagnostics.pca_reference_qc" = {
        k <- p$n_components
        fit <- mdatools::pca(request$target_domain, ncomp = k, center = TRUE,
                            scale = FALSE, method = "svd", do.round = FALSE)
        prediction <- predict(fit, X)
        list(eigenvalues = fit$eigenvals[seq_len(k)], q = prediction$Q[, k],
             t2 = prediction$T2[, k])
    },
    "diagnostics.variance_components" = {
        if (!isTRUE(p$anova_secondary) &&
            (packageVersion("lme4") != "2.0.1" || packageVersion("minqa") != "1.2.8")) {
            stop("The VCA REML reference requires lme4 2.0.1 and minqa 1.2.8")
        }
        group <- factor(p$groups)
        bands <- apply(X, 2L, function(y) {
            fit <- if (isTRUE(p$anova_secondary)) VCA::anovaVCA(y ~ group, data.frame(y, group))
                   else VCA::remlVCA(y ~ group, data.frame(y, group), VarVC = TRUE,
                                     quiet = FALSE, order.data = TRUE)
            intervals <- VCA::VCAinference(fit, alpha = 0.05)
            c(fit$aov.tab[c("group", "error"), "VC"],
              fit$aov.tab["group", "%Total"] / 100,
              as.numeric(intervals$ConfInt$SD$TwoSided["error", c("LCL", "UCL")]))
        })
        stats::setNames(lapply(seq_len(nrow(bands)), function(j) bands[j, ]),
                        c("between_variance", "within_variance", "icc",
                          "within_sd_lower", "within_sd_upper"))
    },
    "model_selection.ranking" = {
        judge <- rep(seq_len(nrow(X)), ncol(X))
        treatment <- factor(rep(seq_len(ncol(X)), each = nrow(X)))
        fit <- agricolae::friedman(judge, treatment, as.vector(X), group = FALSE)
        list(average_ranks = fit$means[levels(treatment), "rankSum"] / nrow(X),
             friedman_statistic = fit$statistics$Chisq,
             friedman_p_value = fit$statistics$p.chisq)
    },
    "diagnostics.regression_metrics" = ,
    "diagnostics.regression_scores" = {
        fit <- modelskill::model_metrics(
            list(prediction = request$target), X[, 1L], extended = TRUE)
        if (request$method == "diagnostics.regression_scores") {
            list(rmse = fit$rmse, mae = fit$mae, r_squared = fit$R2)
        } else {
            list(rmse = fit$rmse, mae = fit$mae, bias = -fit$bias,
                 sep = fit$sep, rpd_rmse = fit$rpd, rpiq_rmse = fit$rpiq,
                 r2 = fit$R2, nrmse = fit$rrmse / 100)
        }
    },
    "utilities.hotelling_t2" = ,
    "utilities.q_residuals" = {
        fit <- specProc::q_residuals(X, ncomp = p$n_components, newdata = X,
                                     conf_level = 1 - p$alpha, method = "jackson",
                                     center = TRUE, scale = FALSE)
        score <- if (request$method == "utilities.hotelling_t2") "t2" else "q"
        limit <- paste0(score, "_limit_", attr(fit, "conf_labels"))
        stats::setNames(list(fit[[score]], fit[[limit]][[1L]]),
                        c(sub("^utilities[.]", "", request$method), "limit"))
    },
    stop("Unknown published reference method")
)
cat(jsonlite::toJSON(result, auto_unbox = TRUE, digits = 17, na = "string"))
