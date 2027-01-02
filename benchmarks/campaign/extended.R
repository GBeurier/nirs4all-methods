# Use round-trippable decimal inputs and outputs for the stock arm.
args <- commandArgs(trailingOnly = TRUE)
x <- as.matrix(read.table("x"))
method <- args[1]
stopifnot(as.character(getRversion()) == "4.3.3")
indicator <- function(k) {
  stopifnot(as.character(packageVersion("ropls")) == "1.34.0")
  suppressPackageStartupMessages(library(ropls))
  y <- scan("y", quiet = TRUE)
  model <- ropls::opls(x, y, predI = 1L, orthoI = k, scaleC = "standard",
                      crossvalI = 7L, permI = 0L, fig.pdfC = "none",
                      info.txtC = "none", plotSubC = "none")
  matrix(as.integer(predict(model, x) > 0.5), ncol = 1)
}
caret_probabilities <- function(kind) {
  stopifnot(packageDescription("caret")$Version == "6.0-94",
            packageDescription("pls")$Version == "2.8-5",
            packageDescription("klaR")$Version == "1.7-4")
  y <- factor(scan("y", quiet = TRUE), labels = c("A", "B", "C"))
  model <- caret::plsda(x, y, ncomp = 1, probMethod = kind, scale = FALSE)
  predict(model, as.matrix(read.table("query")), type = "prob")[,,1]
}
result <- switch(method,
  caret_softmax = caret_probabilities("softmax"),
  caret_bayes = caret_probabilities("Bayes"),
  pls_lda = {
    stopifnot(packageDescription("rchemo")$Version == "0.1-4")
    y <- as.character(scan("y", quiet = TRUE))
    fit <- rchemo::plslda(x, y, nlv = 2, prior = "prop", Xscaling = "none", Yscaling = "none")
    predict(fit, as.matrix(read.table("query")))$posterior
  },
  kennard_stone = {
    stopifnot(packageDescription("prospectr")$Version == "0.2.8")
    pc <- scan("pc", quiet = TRUE)
    selection <- prospectr::kenStone(x, k = 18, metric = "mahal", pc = pc)
    matrix(as.integer(!seq_len(nrow(x)) %in% selection$model), ncol = 1)
  },
  ridge = {
    y <- scan("y", quiet = TRUE)
    z <- scale(x, scale = FALSE)
    fit <- lm.fit(rbind(z, diag(ncol(z))), c(y - mean(y), numeric(ncol(z))))
    mean(y) + z %*% fit$coefficients
  },
  resample_transformer = t(apply(x, 1, function(r) approx(r, n = 31)$y)),
  baseline = scale(x, scale = FALSE),
  standard_scale = scale(x),
  simple_scale = apply(x, 2, function(a) approxfun(range(a), c(0, 1))(a)),
  normalize = sweep(x, 2, apply(x, 2, function(a) norm(matrix(a), "F")), "/"),
  log_transform = log(x),
  robust_snv = t(apply(x, 1, function(a) (a - median(a)) / mad(a))),
  kmeans = {
    init <- as.matrix(read.table("centers"))
    fit <- stats::kmeans(x, centers = init, algorithm = "Lloyd", iter.max = 100L)
    train <- apply(fit$centers, 1, function(center) which.min(rowSums(sweep(x, 2, center)^2)))
    matrix(as.integer(!seq_len(nrow(x)) %in% train), ncol = 1)
  },
  kopls = {
    library(kopls, lib.loc = Sys.getenv("N4M_KOPLS_R_LIB"))
    stopifnot(as.character(packageVersion("kopls", lib.loc = Sys.getenv("N4M_KOPLS_R_LIB"))) == "1.1.2")
    y <- as.matrix(read.table("y"))
    k <- exp(-0.2 * as.matrix(dist(x))^2)
    model <- koplsModel(k, y, 1, 1, "mc", "mc")
    koplsPredict(k, k, k, model, 1, TRUE)$Yhat
  },
  dynamic_pls = {
    q <- scan("query", quiet = TRUE)
    y <- scan("y", quiet = TRUE)
    lagged <- function(a) data.frame(current = a[-1], previous = a[-length(a)])
    fit <- stats::lm(y[-1] ~ current + previous, data = lagged(as.vector(x)))
    matrix(predict(fit, newdata = lagged(q)), ncol = 1)
  },
  pls_da = indicator(0L),
  opls_da = indicator(1L),
  area_normalization = x / rowSums(x),
  snv = t(scale(t(x))),
  derivate = t(diff(t(x))),
  flexible_svd = x %*% svd(x, nu = 0, nv = 2)$v,
  flexible_pca = prcomp(x, rank. = 2)$x,
  row_l2_normalize = x / apply(x, 1, function(r) norm(matrix(r), "F")),
  to_absorbance = -log10(x),
  from_absorbance = 10^(-x),
  detrend = t(lm.fit(cbind(1, seq_len(ncol(x))), t(x))$residuals),
  stop("No R reference for this operation")
)
writeLines(apply(result, 1, function(row) paste(sprintf("%.17g", row), collapse = " ")), "results")
