# PLS-logistic: an R `pls` and `mgcv` reference for two evaluated scopes

The 5 December 2026 study of Methods 1.6.0 compared decision scores
on `multiclass_holdout_v1-1735` and `multiclass_holdout_v1-1799`.
The current estimator refuses a fit that fails to converge within `max_iter`.

## The estimator that is checked

`models.classification.pls_logistic` fits a SIMPLS latent space on the centered one-hot class indicators, then a
multinomial logistic model on the `k` score columns. The model is a **baseline-class** multinomial: class 0 is the
baseline with a zero linear predictor, each of the other `K - 1` classes has a free intercept and `k` slope
coefficients, and only the slopes carry a ridge penalty `lambda = 1e-4`. The objective is

    -2 l(beta) + lambda * sum over non-baseline classes of ||slopes||^2

(equivalently `-l(beta) + (lambda / 2) * ||slopes||^2`). The decision scores are the linear predictors relative to the
baseline class. Changing the baseline changes which coefficients are
penalized. Match the class order, latent space and penalty before comparing
two implementations.

## The reference chain

| stage | call | package |
|---|---|---|
| latent space | `pls::simpls.fit(X, one_hot, ncomp = k, center = TRUE)`; held-out scores `(X_eval - Xmeans) %*% projection` | R 4.3.3, pls 2.8-5 |
| model | `mgcv::gam(list(y ~ s(t1, bs = 're') + ... + s(tk, bs = 're'), ~ s(t1, bs = 're') + ... + s(tk, bs = 're')), family = multinom(K = n_classes - 1), sp = rep(1e-4, k * (n_classes - 1)), control = gam.control(scalePenalty = FALSE, epsilon = 1e-14, maxit = 500))`, then `predict(type = "link")` with a zero baseline column | R 4.3.3, mgcv 1.9-3 |

Here a numeric score contributes one ridge-penalized coefficient.
`scalePenalty = FALSE` preserves the supplied penalty and the intercept
is unpenalized. The comparison checks the score equations at `1e-11`,
the recomputed linear predictors at `1e-12` and the iteration count
against `maxit`. A fitted probability alone cannot check the baseline
convention because adding the same constant to every logit leaves the
probabilities unchanged.

See [the reference implementation](https://github.com/GBeurier/nirs4all-methods/blob/main/benchmarks/cross_binding/classification_third_party.py)
and `benchmarks/cross_binding/run_classification_reference_chain.py` for
the fitted model and the inputs used by the comparison.
