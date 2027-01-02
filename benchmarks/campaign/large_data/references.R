# Read exactly the row-major doubles used for the native call.
args <- commandArgs(trailingOnly = TRUE)
method <- args[1]
n <- as.integer(args[2])
p <- as.integer(args[3])
limit <- as.numeric(args[4])
package <- args[5]
options(warn = -1, mc.cores = 1)
Sys.setenv(TZ = "UTC")
options(error = function() {
    writeLines(geterrmessage(), "failure")
    quit(status = 1)
})
suppressPackageStartupMessages(library(package, character.only = TRUE))
if ("data.table" %in% loadedNamespaces()) data.table::setDTthreads(1L)
invisible(grDevices::pdf(NULL))
set.seed(0)

values <- function(name) readBin(name, "double", file.size(name) / 8)
X <- matrix(values("x"), n, p, byrow = TRUE)
if (file.exists("target")) B <- matrix(values("target"), ncol = p, byrow = TRUE)
labels <- as.integer(values("labels"))
G <- as.integer(values("groups"))
if (method == "model_selection.mixed_effects") G <- factor(G)
y <- values("y")
Y <- matrix(y, n, byrow = TRUE)
if (length(y) > n) y <- Y
widths <- c(p %/% 2, p - p %/% 2)
if (package == "multiblock") {
    first <- seq_len(widths[1])
    D <- data.frame(Y = I(Y), A = I(X[, first]), B = I(X[, -first]))
}
colnames(X) <- paste0("x", seq_len(p))
if (method == "models.specialized.recursive") X0 <- tail(X, 16)
da <- method == "models.classification.pls_da"
backward <- method == "selection.bipls"
components <- if (backward) 10 else 2
scaled <- method == "models.multiblock.mb_pls_standardized_simpls"

if (method %in% c("models.mixed.mixed_model", "models.genomic.hybrid_gblup"))
    source(file.path(args[6], "parity/genomic/stock_fits.R"))
if (method == "models.mixed.mixed_model") {
    dat <- data.frame(y, treatment = factor(labels), block = factor(G))
    ctl <- mixed_lmer_control()
}
if (method == "models.genomic.hybrid_gblup") {
    h <- data.frame(i = c(labels + 1L, seq_len(nrow(B))), j = c(G + 1L, seq_len(nrow(B))),
        y = c(y, rep(NA_real_, nrow(B))))
    cols <- seq_len(p / 2)
    ctl <- hybrid_control()
}
if (package == "AGHmatrix") {
    tree <- data.frame(seq_len(n), labels, G)
    if (method == "utilities.genomic.single_step") {
        A <- Amatrix(tree, ploidy = 2)
        ids <- as.character(seq_len(n))
        A <- A[ids, ids]
        typed <- seq(1, n, 3)
        z <- sweep(X[typed, ], 2, colMeans(X))
        spread <- sum(colMeans(z^2) - colMeans(z)^2)
        K <- tcrossprod(z) / spread + diag(0.1, length(typed))
        dimnames(K) <- list(ids[typed], ids[typed])
    }
}
if (package == "gaston") {
    RcppParallel::setThreadOptions(numThreads = 1L)
    options(gaston.auto.set.stats = FALSE)
    bed <- gaston::as.bed.matrix(X)
    chr <- as.integer(values("axis")) + 1L
    bed@snps$chr <- chr
}

calculate <- function() switch(method,
    diagnostics.approximate_press =
        pls::plsr(y ~ X, ncomp = 10, validation = "LOO", method = "simpls"),
    diagnostics.bh_adjust = p.adjust(X[, 1], "BH"),
    diagnostics.cluster_jaccard_matrix = OTclust::jaccard(labels+1, G+1),
    diagnostics.energy_distance = {
        sizes <- tabulate(G + 1L)
        observed <- energy::eqdist.e(X[order(G), ], sizes, method = "original")
        draws <- replicate(19, energy::ksample.e(X, sizes, method = "original", ix = sample.int(n)))
        list(observed, draws)
    },
    diagnostics.holm_adjust = p.adjust(X[, 1], "holm"),
    diagnostics.local_density = dbscan::lof(X, minPts = 21),
    diagnostics.model_selection =
        caret::oneSE(data.frame(RMSE = rowMeans(X), RMSESD = apply(X, 1, sd)), "RMSE", p, FALSE),
    diagnostics.pca_monitor =
        predict(mdatools::pca(X, ncomp = 5, method = "svd", scale = FALSE), B),
    diagnostics.pca_reference_qc = predict(mdatools::pca(B, ncomp = 5), X),
    diagnostics.permanova =
        vegan::adonis2(X~labels, method = "euclidean", permutations = 19),
    diagnostics.permdisp =
        vegan::permutest(vegan::betadisper(dist(X), as.factor(G), type = "centroid", bias.adjust = TRUE), permutations = 19),
    diagnostics.pls_diagnostics =
        predict(mdatools::pls(X, y, ncomp = 2, scale = TRUE, method = "simpls"), X),
    diagnostics.pls_monitoring =
        predict(mdatools::pls(X, y, ncomp = 2, scale = TRUE, method = "simpls"), B),
    diagnostics.regression_metrics = {
        scores <- caret::postResample(X[, 1], y)
        error <- X[, 1] - y
        sep <- sd(error)
        rmse <- scores[["RMSE"]]
        c(scores[c("RMSE", "MAE")], bias = mean(error), sep = sep,
            rpd = sd(y) / sep, rpiq = IQR(y) / rmse, nrmse = rmse / mean(y),
            r2 = 1 - sum(error^2) / sum((y - mean(y))^2))
    },
    diagnostics.regression_scores = modelskill::model_metrics(y, X[, 1]),
    diagnostics.variance_components =
        lapply(seq_len(p), function(j) VCA::remlVCA(v ~ group, data.frame(v = X[, j],
            group = as.factor(G)), VarVC = TRUE)),
    filters.x_outlier = robustbase::covMcd(prcomp(X, rank. = 20)$x, nsamp = 500),
    model_selection.mixed_effects =
        summary(lme4::lmer(y ~ 0 + X + (1 | G), REML = TRUE,
            control = lme4::lmerControl(optimizer = "bobyqa"))),
    model_selection.ranking =
        agricolae::friedman(rep(seq_len(n), p), rep(seq_len(p), each = n), as.vector(X),
            group = FALSE),
    models.classification.opls_da =,
    models.classification.pls_da =,
    models.pls.opls = predict(ropls::opls(
        X, y, predI = if (da) 2L else 1L, orthoI = if (da) 0L else 1L,
        scaleC = "standard", crossvalI = 7L,
            permI = 0L, fig.pdfC = "none", info.txtC = "none", plotSubC = "none"
    ), X),
    models.classification.pls_lda =
        predict(rchemo::plslda(X, as.character(y), nlv = 2, prior = "prop",
            Xscaling = "none", Yscaling = "none"), X),
    models.classification.pls_qda =
        predict(rchemo::plsqda(X, as.character(y), nlv = 2, prior = "prop",
            Xscaling = "none", Yscaling = "none"), X),
    models.ensembles.componentwise_boosting =
        predict(mboost::glmboost(X, y, center = TRUE,
            control = mboost::boost_control(mstop = 100, nu = .1)), newdata = X),
    models.genomic.gblup =,
    models.genomic.rkhs = {
        # Factor once per genotype, then expand to the replicated plot design.
        markers <- X[!duplicated(G), ]
        freq <- colMeans(markers) / 2
        Z <- sweep(rbind(markers, B), 2, 2 * freq) / sqrt(2 * sum(freq * (1 - freq)))
        train <- seq_len(nrow(markers))
        test <- nrow(markers) + seq_len(nrow(B))
        if (method == "models.genomic.rkhs") {
            K <- exp(-as.matrix(dist(Z))^2)
            eig <- eigen(K[train, train], symmetric = TRUE)
            keep <- eig$values > length(train) * .Machine$double.eps * eig$values[1]
            V <- eig$vectors[, keep, drop = FALSE]
            d <- sqrt(eig$values[keep])
            Z <- rbind(sweep(V, 2, d, "*"), sweep(K[test, train] %*% V, 2, d, "/"))
        }
        Z <- 10 * Z
        fit <- rrBLUP::mixed.solve(y, Z = Z[G + 1L, ], method = "REML")
        drop(fit$beta) + drop(Z[test, ] %*% fit$u)
    },
    models.genomic.hybrid_gblup = {
        z <- parent_design(X[match(seq_len(nrow(B)), h$i), cols],
            X[match(seq_len(nrow(B)), h$j), -cols], h)
        hybrid_stock(h, z$m, z$f, z$s, is.na(h$y), ctl)
    },
    utilities.genomic.pedigree = Amatrix(tree, ploidy = 2),
    utilities.genomic.single_step = Hmatrix(A, K, method = "Martini"),
    models.mixed.mixed_model = {
        fit <- lme4::lmer(y ~ treatment + (1 | block), dat, REML = TRUE, control = ctl)
        c(lme4::VarCorr(fit)$block[1], sigma(fit)^2)
    },
    models.heads.pls_cox =
        predict(plsRcox::coxplsDR(X, time = y[, 1], event = y[, 2], ncomp = 2L,
            scaleX = TRUE, scaleY = FALSE, modepls = "regression", allres = TRUE,
            ties = "breslow"), newdata = X, type = "lp", reference = "zero"),
    models.heads.pls_glm =
        predict(plsRglm::plsRglm(y, X, nt = 2, modele = "pls-glm-family",
            family = gaussian(), verbose = FALSE), newdata = X),
    models.local.lw_pls =
        predict(lwpls::lwpls_fit(X, y, num_comp = 2L, localization = 3,
            neighbors = NULL, similarity = "euclidean", scale = FALSE, robust = FALSE), X),
    models.multiblock.mb_pls =,
    models.multiblock.mb_pls_standardized_simpls =
        predict(MBAnalysis::MBPLS(X = as.data.frame(X), Y = as.data.frame(Y),
            block = widths, name.block = c("A", "B"), ncomp = 2L,
            scale = scaled, scale.block = scaled, scale.Y = scaled),
            newdata = as.data.frame(X), ncomp = 2L),
    models.multiblock.o2pls =
        predict(OmicsPLS::o2m(X, Y, n = 2L, nx = 1L, ny = 1L, stripped = TRUE), X, XorY = "X"),
    models.multiblock.rosa =
        predict(multiblock::rosa(Y ~ A + B, data = D, ncomp = 2L, canonical = TRUE,
            validation = "none"), newdata = D, ncomp = 2L),
    models.multiblock.so_pls =
        predict(multiblock::sopls(Y ~ A + B, data = D, ncomp = c(1L, 1L),
            validation = "none"), newdata = D, ncomp = c(1L, 1L)),
    models.pls.cppls =
        predict(pls::cppls(y ~ X, ncomp = 2, lower = .5, upper = .5), newdata = list(X = X),
            ncomp = 2),
    models.pls.kernel =
        predict(rchemo::dkplsr(X, Y, nlv = 2, kern = "rchemo::krbf", gamma = 1/p), X),
    models.pls.kernel_rosipal_trejo =
        predict(rchemo::kplsr(X, Y, nlv = 2, kern = "rchemo::krbf", gamma = 1/p), X),
    models.pls.pcr =
        predict(pls::pcr(y ~ X, ncomp = 2, scale = TRUE, validation = "none"),
            newdata = list(X = X), ncomp = 2),
    models.pls.pls_fit_simple =
        predict(mdatools::pls(X, Y, ncomp = 2, center = TRUE, scale = TRUE, method = "simpls"), X),
    models.pls.pls_regression =
        predict(pls::plsr(y ~ X, ncomp = 10, scale = TRUE, method = "oscorespls",
            validation = "none"), newdata = list(X = X), ncomp = 10),
    models.regularized.continuum_regression =
        JICO::continuum(X, Y, lambda = 0, gam = .5, om = 2L, verbose = FALSE),
    models.regularized.robust_pls =
        chemometrics::prm(X, y, a = 2, fairct = 4, opt = "median", usesvd = FALSE),
    models.sparse.group_sparse_pls =
        predict(sgPLS::gPLS(X, Y, ncomp = 2L, mode = "regression",
            keepX = as.integer(rep(p/10, 2)), ind.block.x = seq(10, p-10, 10), scale = TRUE), X),
    models.sparse.sparse_pls_da =
        predict(spls::splsda(X, y+1L, K = 2, eta = .05, classifier = "lda", scale.x = TRUE), X),
    models.sparse.sparse_simpls =
        predict(spls::spls(X, Y, K = 2, eta = .05, scale.x = FALSE, scale.y = FALSE), X),
    models.specialized.missing_aware_nipals =
        predict(mixOmics::pls(X, Y, ncomp = 2L, mode = "regression", scale = FALSE), X),
    models.ensembles.boosting_pls =,
    models.regularized.ridge_pls =
        predict(pls::plsr(y ~ X, ncomp = 2, method = "simpls", scale = FALSE),
            newdata = list(X = X), ncomp = 2),
    models.specialized.recursive =
        predict(pls::plsr(y0 ~ X0, ncomp = 2, data = list(y0 = tail(y, 16), X0 = X0),
            method = "simpls", scale = FALSE), newdata = list(X0 = X), ncomp = 2),
    preprocessing.baselines.modpoly =
        baseline::baseline(X, method = "modpolyfit", degree = 2, rep = 250, tol = .001),
    preprocessing.baselines.rolling_ball = baseline::baseline.rollingBall(X, wm = 20, ws = 5),
    preprocessing.derivatives.second_derivative =
        prospectr::gapDer(X, m = 2, w = 1, s = 1, delta.wav = 1),
    preprocessing.scatter.area_normalization = mdatools::prep.norm(X, type = "area"),
    preprocessing.scatter.emsc = EMSC::EMSC(X, model = EMSC::EMSC_model(X, degree = 2)),
    preprocessing.scatter.local_snv = PSNV::psnv(X, 11, method = "simple"),
    preprocessing.scatter.piecewise_msc = PSNV::lmsc(X, 3, colMeans(X)),
    preprocessing.scatter.piecewise_snv = PSNV::lsnv(X, 3),
    preprocessing.scatter.msc = prospectr::msc(X, ref_spectrum = colMeans(X)),
    preprocessing.scatter.snv =,
    preprocessing.scatter.weighted_snv = prospectr::standardNormalVariate(X),
    preprocessing.signal_conversion.kubelka_munk = mdatools::prep.ref2km(X),
    preprocessing.transfer.direct_standardization = predict(specProc::ds(B, X, ncomp = NULL), X),
    preprocessing.transfer.piecewise_direct_standardization =
        predict(specProc::pds(B, X, win = 2, ncomp = 5, alpha = 0), X),
    preprocessing.transfer.slope_bias =
        vapply(1:p, function(j) predict(specProc::slope_bias(predicted = X[, j],
            reference = y), X[, j]), numeric(n)),
    selection.bipls =,
    selection.interval_select = mdatools::ipls(
        X, y, glob.ncomp = components, int.ncomp = components, cv = 3,
            scale = FALSE, cv.scope = "local",
        int.limits = if (backward) cbind(seq(1, p, p/10), seq(p/10, p, p/10)) else cbind(1:(p-9), 10:p),
        int.niter = if (backward) 9 else 1, method = if (backward) "backward" else "forward",
        ncomp.selcrit = "min", silent = TRUE
    ),
    selection.bve =
        plsVarSel::bve_pls(y, X, ncomp = 10, ratio = .75, VIP.threshold = 1),
    selection.ga = plsVarSel::ga_pls(y, X),
    selection.enpls_fs =
        enpls::enpls.fs(x = X, y = y, parallel = 1L, maxcomp = 2L, reptimes = 5L),
    selection.genomic.marker_qc = {
        snps <- gaston::set.hwe(gaston::set.stats(bed), method = "exact")@snps
        which(apply(X, 2, var) > 0 & snps$maf >= 0.1 & snps$callrate == 1 &
            snps$hwe >= 0.01) - 1L
    },
    selection.genomic.ld_prune = {
        stats <- gaston::set.stats(bed)
        kept <- integer()
        for (loci in split(seq_len(p), chr)) {
            r2 <- gaston::LD(stats, lim = range(loci))
            local <- integer()
            for (j in seq_along(loci)) {
                prior <- local[j - local < 50]
                if (!any(r2[j, prior] > 0.8)) local <- c(local, j)
            }
            kept <- c(kept, loci[local])
        }
        kept - 1L
    },
    selection.ipw =
        plsVarSel::ipw_pls(y, X, ncomp = 10, no.iter = 10, IPW.threshold = .01, scale = TRUE),
    selection.rep =
        plsVarSel::rep_pls(y, X, ncomp = 10, ratio = .75, VIP.threshold = .5, N = 3),
    selection.shaving =
        plsVarSel::shaving(y, X, ncomp = 10, method = "SR",
            prop = .2, min.left = 2, comp.type = "CV", validation = "CV", segments = 10),
    selection.st =
        plsVarSel::stpls(y ~ X, data = data.frame(y = y, X = I(X)), ncomp = 5,
            shrink = seq(.1, .9, .1), validation = "CV", segments = 10),
    selection.swpa_pls =
        plsVarSel::spa_pls(y, X, ncomp = 2, N = 10, ratio = .75, Qv = 10),
    selection.t2 = {
        j <- sample(n, n * .75)
        plsVarSel::T2_pls(y[j], X[j, ], y[-j], X[-j, ], ncomp = 10, alpha = c(.2, .15, .1, .05))
    },
    selection.uve = plsVarSel::mcuve_pls(y, X, ncomp = 2, N = 3, ratio = .75),
    selection.wvc =,
    selection.wvc_threshold =
        plsVarSel::WVC_pls(y, X, ncomp = 2,
            threshold = if (method == "selection.wvc_threshold") .5 else NULL),
    splitters.kennard_stone =
        prospectr::kenStone(X, k = as.integer(n*.75), metric = "euclid"),
    splitters.split_splitter = twinning::twin(X, r = 4),
    utilities.hotelling_t2 =,
    utilities.q_residuals =
        specProc::q_residuals(X, ncomp = 5, newdata = X, conf_level = .95,
            method = "jackson", center = TRUE, scale = FALSE),
    utilities.sweep =
        plsdof::ridge.cv(X, y, lambda = c(.01, .1, 1, 10), groups = (seq_len(n) - 1) %% 5 + 1,
            k = 5, compute.jackknife = FALSE),
    utilities.transfer_metrics = FactoMineR::coeffRV(X, B),
    stop("Unknown R reference")
)

cpu <- function() sum(proc.time()[1:2])
writeLines(as.character(packageVersion(package)), "ready")
start <- cpu()
best <- Inf
count <- 1
for (batch in 1:5) {
    before <- cpu()
    for (j in seq_len(count)) invisible(calculate())
    elapsed <- cpu() - before
    used <- cpu() - start
    if (used > limit) {
        file.create("expired")
        break
    }
    if (elapsed >= .003) {
        best <- min(best, elapsed / count)
        writeLines(sprintf("%.12g", best), "cpu")
    }
    if ((batch >= 2 && elapsed >= .5) || used + max(.016, 1.5 * elapsed) > limit) break
    count <- min(10000, max(1, ceiling(.016 * count / max(elapsed, .0002))))
}
