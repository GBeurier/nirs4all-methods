# Live comparisons. Only estimates leave R. No reference implementation or
# package data is distributed here. Run with the locally built n4m package.
suppressPackageStartupMessages(library(n4m))
suppressPackageStartupMessages(library(lme4))
suppressPackageStartupMessages(library(sommer))
options(digits = 12)
for (pkg in c("lme4", "nlme", "MASS", "sommer"))
  print(c(pkg, packageDescription(pkg)$Version, packageDescription(pkg)$License))
source(file.path(dirname(sub("^--file=", "", grep("^--file=", commandArgs(), value = TRUE)[1])),
                 "stock_fits.R"))
ctl <- mixed_lmer_control()
sc <- mixed_sommer_control()
compare <- function(d, fixed, random, full, grouping, classify, reml = TRUE) {
  model <- n4m_mixed_model(fixed, random, data = d, reml = reml)
  fit <- n4m_fit_result(model)
  m <- lmer(full, d, REML = reml, control = ctl)
  variances <- c(vapply(VarCorr(m), function(v) v[1], 0), sigma(m)^2)
  if (length(variances) == 3 && !is.null(grouping)) variances <- variances[c(2,1,3)]
  scaled <- function(v) max(abs(drop(fit$variance) - v) / pmax(1, v))
  err <- scaled(unname(variances))
  ll <- abs(fit$likelihood - as.numeric(logLik(m))) / df.residual(m)
  pred <- predict(model, classify = classify)
  if (classify %in% names(ranef(m))) {
    b <- ranef(m)[[classify]]
    ref <- mean(predict(m, re.form = NA)) + b[match(pred$levels, rownames(b)),1]
  } else {
    ref <- tapply(predict(m, re.form = NA), d[[classify]], mean)[pred$levels]
  }
  delta <- max(abs(ref - drop(pred$mean)))
  print(c(lme4 = err, likelihood = ll, means = delta))
  stopifnot(err < 1e-5, ll < 1e-7, delta < 1e-5)
  if (!is.null(grouping)) {
    n <- mixed_lme(fixed, grouping, d, reml)
    v <- suppressWarnings(as.numeric(nlme::VarCorr(n)[, "Variance"]))
    print(c(nlme = scaled(na.omit(v))))
    stopifnot(scaled(na.omit(v)) < 1e-5)
  }
  if (reml) {
    s <- mmes(fixed, random = random, data = d, control = sc)
    v <- as.numeric(unlist(s$theta))
    print(c(sommer = scaled(v)))
    stopifnot(scaled(v) < 1e-5)
  }
  model
}
sleep <- as.data.frame(sleepstudy)
for (reml in c(TRUE, FALSE))
  z <- compare(sleep, Reaction ~ Days, ~Subject, Reaction ~ Days + (1|Subject),
               ~1|Subject, "Subject", reml)
i <- 0:182
a <- factor(i %% 9)
b <- factor((i %/% 9) %% 7)
x <- sin(i * 0.8)
y <- 3 + x / 4 + sin(as.numeric(a)) + cos(2 * as.numeric(b)) + cos(i * 1.7) / 2
crossed <- data.frame(y, a, b, x)
z <- compare(crossed, y ~ x, ~a + b, y ~ x + (1|a) + (1|b), NULL, "a")
b <- interaction(a, i %% 4)
y <- 3 + x / 4 + sin(as.numeric(a)) + cos(2 * as.numeric(b)) + sin(i * 1.7) / 2
nested <- data.frame(y, a, b, x)
z <- compare(nested, y ~ x, ~a + b, y ~ x + (1|a) + (1|b), ~1|a/b, "a")
o <- MASS::oats
o$N <- factor(o$N, ordered = FALSE)
o$plot <- interaction(o$B, o$V)
oats <- compare(o, Y ~ V*N, ~B + plot, Y ~ V*N + (1|B) + (1|plot), ~1|B/plot, "V")
# ASReml-R 4.2, pp. 104-106. Check printed precision separately from
# converged REML and retain the signed differences.
asr <- n4m_mixed_model(Y ~ V*N, ~B + B:V, data = o)
fit <- n4m_fit_result(asr)
p <- predict(asr, classify = "V:N")
# In this balanced split plot the three independent mean squares have
# scaled chi-square distributions. Their variances are 2 MS^2 / df at the fit.
strata <- anova(lm(Y ~ B + V*N + B:V, data = o))[c("B", "B:V", "Residuals"), ]
ms <- strata[["Mean Sq"]]
A <- rbind(c(1,-1,0)/12, c(0,1,-1)/4, c(0,0,1))
oats_error <- c(component = max(abs(fit$variance - A %*% ms)),
                component_se = max(abs(fit$variance_se - sqrt(A^2 %*% (2*ms^2/strata$Df)))))
print(oats_error)
stopifnot(max(oats_error) < 1e-8)
stopifnot(max(abs(n4m_fit_result(oats)$variance - fit$variance)) < 1e-6)
printed <- c(80,98.5,114.66667,124.83333,86.66667,108.5,117.16667,126.83333,
             71.5,89.66667,110.83333,118.5)
print(p$pvals)
stopifnot(all(round(drop(p$mean), 5) == printed),
          all(round(p$std_error, 6) == 9.106977),
          round(p$sed[1,2], 6) == 7.682954, round(p$sed[1,5], 6) == 9.715025)
print(cbind(variance_diff = drop(fit$variance) - c(214.4906,106.0686,177.0946),
            se_diff = drop(fit$variance_se) - c(168.66037,67.88201,37.33601)))
print(c(se = p$std_error[1] - 9.106977, within = p$sed[1,2] - 7.682954,
        between = p$sed[1,5] - 9.715025))
plots <- expand.grid(genotype = factor(LETTERS[1:8]), trial = factor(1:3), rep = 1:4)
g <- as.integer(plots$genotype)
t <- as.integer(plots$trial)
plots$yield <- 20 + t + 3*sin(g) + cos(t*g) + 0.5*sin(2*g + t + plots$rep*1.6)
plots$cell <- interaction(plots$genotype, plots$trial)
net <- compare(plots, yield ~ trial, ~genotype + cell,
               yield ~ trial + (1|genotype) + (1|cell), ~1|genotype/cell, "genotype")
network <- n4m_mixed_model(yield ~ trial, ~genotype + genotype:trial, data = plots)
print(n4m_fit_result(network)$variance)
print(predict(network, classify = "genotype")$pvals)
print(vpredict(network, h2 ~ V1/(V1 + V2 + V3)))
stopifnot(max(abs(n4m_fit_result(network)$variance - n4m_fit_result(net)$variance)) < 1e-7)

# The RCB example in section 6.2 is the Nebraska data in nlme::Wheat2.
w <- as.data.frame(nlme::Wheat2)
w$Variety <- w$variety
w$Rep <- factor(w$Block, ordered = FALSE)
fit <- n4m_mixed_model(yield ~ Variety, ~idv(Rep), ~idv(units), data = w)
wheat <- predict(fit, classify = "Variety")
stopifnot(identical(n4m_fit_result(fit)$variance_names, c("Rep!Rep", "units!units", "units!R")),
          all(round(wheat$mean[1:6], 4) == c(29.4375, 26.075, 25.5625, 21.65, 30.3, 28.0625)),
          all(round(wheat$std_error[1:6], 6) == 3.855687),
          round(wheat$avsed, 6) == 4.979075)
print(head(wheat$pvals))
# Use an installed package or its extracted data file, never a vendored copy.
source_file <- Sys.getenv("N4M_SLATEHALL")
if (nzchar(source_file) || requireNamespace("agridat", quietly = TRUE)) {
  sh <- if (nzchar(source_file)) read.table(source_file, header = TRUE, stringsAsFactors = TRUE) else
    agridat::kempton.slatehall
  sh$RowBlk <- interaction(sh$rep, sh$row, drop = TRUE)
  sh$ColBlk <- interaction(sh$rep, sh$col, drop = TRUE)
  m <- n4m_mixed_model(yield ~ gen, ~RowBlk + ColBlk, data = sh)
  r <- n4m_fit_result(m)
  # Remove the Gaussian constant omitted from the printed REML criterion.
  ll <- r$likelihood + (nrow(sh) - r$rank)*log(2*pi)/2
  print(c(slatehall = ll))
  barley <- predict(m, classify = "gen")
  print(head(barley$pvals))
  stopifnot(round(ll, 4) == -708.1182,
            all(round(barley$mean[1:6], 3) == c(1284.374, 1549.437, 1420.574, 1452.114, 1534.198, 1527.895)),
            all(round(barley$std_error[1:6], 5) == 54.68156),
            round(barley$avsed, 4) == 62.0448)
  print(cbind(variance_diff = drop(r$variance) - c(16777.223, 15884.135, 8045.005),
              se_diff = drop(r$variance_se) - c(5359.352, 5127.257, 1336.074)))
  # Independent observation-space calculation at the fitted variances.
  # Check the score as well as the curvature used for the component errors.
  X <- model.matrix(~gen, sh)
  kernels <- list(outer(sh$RowBlk, sh$RowBlk, "=="),
                  outer(sh$ColBlk, sh$ColBlk, "=="), diag(nrow(sh)))
  J <- solve(Reduce("+", Map("*", kernels, as.list(drop(r$variance)))))
  JX <- J %*% X
  P <- J - JX %*% solve(crossprod(X, JX), t(JX))
  Py <- P %*% sh$yield
  W <- vapply(kernels, function(K) drop(K %*% Py), numeric(nrow(sh)))
  trace <- vapply(kernels, function(K) sum(P * K), 0)
  score <- (drop(crossprod(W, Py)) - trace)/2
  se <- sqrt(diag(solve(crossprod(W, P %*% W)/2)))
  slate_error <- c(score = max(abs(score)), component_se = max(abs(se - drop(r$variance_se))))
  print(slate_error)
  stopifnot(slate_error[1] < 1e-9, slate_error[2] < 1e-7)
  no_col <- n4m_mixed_model(yield ~ gen, ~RowBlk, data = sh)
  both <- lmer(yield ~ gen + (1|RowBlk) + (1|ColBlk), sh, control = ctl)
  row_only <- lmer(yield ~ gen + (1|RowBlk), sh, control = ctl)
  delta <- r$likelihood - n4m_fit_result(no_col)$likelihood
  stopifnot(abs(delta - as.numeric(logLik(both) - logLik(row_only))) < 1e-7)
  print(c(likelihood_difference = delta))
  # Correlated plots, ASReml-R 4.2 manual section 7.6, printed values.
  sh[c("row", "col")] <- lapply(sh[c("row", "col")], factor)
  constant <- (nrow(sh) - 25)*log(2*pi)/2
  field <- function(random, criterion, components, errors, means, std_error, avsed) {
    m <- n4m_mixed_model(yield ~ gen, random, ~ar1v(row):ar1(col), data = sh)
    r <- n4m_fit_result(m)
    p <- predict(m, classify = "gen")
    print(c(criterion = r$likelihood + constant, avsed = p$avsed))
    print(cbind(ours = drop(r$variance), manual = components, se = drop(r$variance_se), manual_se = errors))
    fixed <- components == 1
    relative <- function(a, b) max(abs(a/b - 1)[!fixed])
    stopifnot(abs(r$likelihood + constant - criterion) <= 1.5e-4,
              relative(drop(r$variance), components) < 1e-3,
              relative(drop(r$variance_se), errors) < 5e-3,
              max(abs(p$mean[1:6]/means - 1)) < 1e-4, max(abs(p$std_error[1:6]/std_error - 1)) < 1e-3,
              abs(p$avsed/avsed - 1) < 1e-3)
  }
  field(~0, -700.3226, c(1, .4583760, 38749.83, .6837836), c(NA, .08259721, 7728.136, .06328472),
        c(1257.980, 1501.444, 1404.987, 1412.568, 1514.480, 1553.458),
        c(64.61798, 64.98182, 64.62953, 64.90618, 65.59235, 64.14967), 59.05232)
  field(~units, -696.8227, c(4861.842, 1, .6826484, 45798.13, .8437782),
        c(1787.924, NA, .1022922, 16676.22, .06845720),
        c(1245.582, 1516.234, 1403.984, 1404.918, 1471.612, 1521.937),
        c(97.87574, 97.86387, 98.25652, 98.00409, 98.37730, 97.98780), 60.51089)
  # Tensor splines of the same field, fit printed in the wheat vignette of asremlPlus.
  sh$x <- as.numeric(as.character(sh$row))
  sh$z <- as.numeric(as.character(sh$col))
  sh$x <- sh$x - mean(sh$x)
  sh$z <- sh$z - mean(sh$z)
  m <- n4m_mixed_model(yield ~ rep + gen + x*z,
                       ~spl(z) + dev(x) + spl(x):z + spl(z):x + spl(x):spl(z),
                       data = transform(sh, rep = factor(rep)))
  r <- n4m_fit_result(m)
  printed <- c("spl(z)" = 13338.6895, "dev(x)" = 7663.9934, "spl(x):z" = 523.1984,
               "spl(z):x" = 366.7696, "spl(z):spl(x)" = 3630.2470, "units!R" = 7657.9744)
  ours <- setNames(drop(r$variance), r$variance_names)
  print(cbind(ours, printed = printed[names(ours)]))
  stopifnot(setequal(names(ours), names(printed)),
            abs(r$likelihood + 117*log(2*pi)/2 + 662.1988) < 1.5e-4,
            max(abs(ours/printed[names(ours)] - 1)) < 1e-5)
} else message("Slate Hall skipped, supply agridat or N4M_SLATEHALL")
