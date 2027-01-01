# Synthetic regression cases for cpp/tests/test_mixed_core.cpp.
# Oracle: lme4 2.0-1, GPL (>= 2), independent R process.
library(lme4)
print(packageVersion("lme4"))
i <- 0:47
id <- factor(i %% 12)
x <- (i %% 7) - 3
w <- (2 + i %% 5) / 4
y <- 3 + x / 4 + sin(2 * (i %% 12)) + cos(1.7 * i) / 2
for (reml in c(TRUE, FALSE)) {
  fit <- lmer(y ~ x + (1 | id), weights = w, REML = reml)
  print(c(as.numeric(logLik(fit)), as.numeric(VarCorr(fit)$id),
          sigma(fit)^2, fixef(fit), ranef(fit)$id[1, 1]), digits = 16)
}
# A second design with unequal replication and a missing plot.
keep <- (i %% 5 != 0) & i != 17
fit <- lmer(y ~ x + (1 | id), subset = keep, weights = w, REML = TRUE)
print(c(as.numeric(logLik(fit)), as.numeric(VarCorr(fit)$id),
        sigma(fit)^2, fixef(fit), ranef(fit)$id[1, 1]), digits = 16)
