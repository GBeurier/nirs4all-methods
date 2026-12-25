# PLS-logistic: an R `pls` and `mgcv` reference for two evaluated scopes

This page records why the reference of the PLS-logistic classifier on the scopes `multiclass_holdout_v1-1735` and
`multiclass_holdout_v1-1799` is a chain of two R packages, what was measured against it, and which other
implementations differ from it and why. It states nothing about other scopes or other methods.

## The estimator that is checked

`models.classification.pls_logistic` fits a SIMPLS latent space on the centered one-hot class indicators, then a
multinomial logistic model on the `k` score columns. The model is a **baseline-class** multinomial: class 0 is the
baseline with a zero linear predictor, each of the other `K - 1` classes has a free intercept and `k` slope
coefficients, and only the slopes carry a ridge penalty `lambda = 1e-4`. The objective is

    -2 l(beta) + lambda * sum over non-baseline classes of ||slopes||^2

(equivalently `-l(beta) + (lambda / 2) * ||slopes||^2`). The decision scores are the linear predictors relative to the
baseline class. The first class is the baseline, so the order of the classes has an effect: on classes that the scores
separate well, two orders of the same data gave probabilities up to 0.18 apart. Both properties matter for what can be compared: the latent space must be SIMPLS, and the penalty must
leave the intercepts and the baseline class alone.

## The reference chain

| stage | call | package |
|---|---|---|
| latent space | `pls::simpls.fit(X, one_hot, ncomp = k, center = TRUE)`; held-out scores `(X_eval - Xmeans) %*% projection` | R 4.3.3, pls 2.8-5 |
| model | `mgcv::gam(list(y ~ s(t1, bs = 're') + ... + s(tk, bs = 're'), ~ s(t1, bs = 're') + ... + s(tk, bs = 're')), family = multinom(K = n_classes - 1), sp = rep(1e-4, k * (n_classes - 1)), control = gam.control(scalePenalty = FALSE, epsilon = 1e-14, maxit = 500))`, then `predict(type = "link")` with a zero baseline column | R 4.3.3, mgcv 1.9-3 |

A random-effect smooth `s(t, bs = "re")` is a plain ridge term on one coefficient; the intercept carries no smooth and
is free, and the baseline class is mgcv's own. mgcv minimizes `-2 l + sp * beta' S beta`, so `sp = lambda`.
`scalePenalty = FALSE` is required (with its default the penalty is rescaled and the result is 0.185 away) and
`epsilon = 1e-14` tightens the Newton convergence. The whole chain is R: it is driven through `Rscript` from the Python
SDK graph and is **not** a hybrid of languages. Each fit is checked after the fact: the baseline-class score equations
of the archived fit are recomputed in NumPy and must hold to `1e-11`, the fitted link must equal the recomputed one to
`1e-12`, and the mgcv iteration count must stay below `maxit`.

This chain is the reference of the two scopes above. It is **not** presented as "R" or "mgcv" being interchangeable
with the Methods estimator: it is a declared composition (`composition.components`, `composition.scope` in the
reference row) valid for this objective and these scopes only.

## What was measured

Every figure is the maximum absolute difference of the declared field (`decision_scores`); labels are compared
exactly and agree on every held-out row. The tolerance of the field is `1e-8`, the one the staged scope already
declared, and was not changed. The two `-matched-routes` cases also archive `prediction_probabilities`; the chain
archive of those cases carries the same field, computed as the multinomial inverse link of the chain's own scores
(softmax with the baseline class at zero, the formula that reproduces the binding's own probabilities bit for bit, and
the response of `mgcv`'s multinomial family), so that the archives of a case expose the same fields and open together in
the browser comparison. The comparisons against the chain therefore cover labels, scores and probabilities there.

| comparison | 1735 (k = 2) | 1799 (k = 1) |
|---|---|---|
| portable Methods SDK pipeline vs the chain | 1.29e-12 | 2.91e-12 |
| n4m C++ pipeline (role runner inside the same SDK graph) vs the chain | 1.29e-12 | 2.91e-12 |
| standalone C++ CLI (direct, portable build) vs the chain run directly | 1.29e-12 | 2.91e-12 |
| previous SciPy reference (independent SIMPLS and `scipy.optimize.root`) vs the chain | 7.1e-14 | 1.7e-13 |
| the chain run directly (outside the SDK graph) vs the same chain sealed from the SDK graph | 0 (byte identical) | 0 (byte identical) |

On the two `-matched-routes` cases the same comparisons also cover `prediction_probabilities` (portable pipeline, C++
pipeline and standalone C++ CLI against the chain): 1.2e-13 (1735) and 2.2e-13 (1799), with the same tolerance. The
exact comparison of the C++ pipeline with the portable pipeline (tolerance 0, bit identical on labels, scores and
probabilities) is kept beside it; it is the claim about the n4m numerics, the chain is the claim about the reference.

The SDK archive and the CLI receipt use the same chain, versions, parameters and held-out rows. The C++ builds with BLAS
and OpenMP were run directly and agree with the portable build to `1e-12`.

## Alternates that differ, and why

They stay in the evidence as measured rows with their numbers and the same tolerance. They are external warnings, not
failures of either side, because each is a different formulation:

* **scikit-learn** (`PLSRegression` then `LogisticRegression`, pinned runtime scikit-learn 1.4.2): 0.0956 (1735) and
  0.0320 (1799) from the chain. Two causes. `PLSRegression` is NIPALS PLS2, whose deflation of a multi-column response
  differs from SIMPLS for `k >= 2`, so the latent space differs (at `k = 1` they coincide, which is why 1799 differs
  only by the penalty). And `LogisticRegression` penalizes the coefficients of all `K` classes symmetrically, whereas the
  Methods objective penalizes `K - 1` slope vectors against a baseline class. With the same SIMPLS scores the symmetric
  penalty alone moves the scores by 0.126 (1735) and 0.032 (1799) (direct run, not archived).
* **`nnet::multinom`** is a baseline-class model but its decay also shrinks the intercepts: 5.2e-4 and 9.9e-5 from the
  chain on the same scores (direct run, not archived).

## What the catalogue records

For this method the canonical reference is the declared R chain, in both execution modes: the direct CLI scenarios
and the n4a scenarios carry the same reference row (same name, language, version string and component list), and the
n4m C++ results are compared with it by the standalone C++ CLI and by the C++ pipeline. The reference row declares a
`composition` so the metadata contract can tell a deliberately declared chain from an undeclared composite; a row with
the same symbol and no declaration stays an analytical control and cannot become canonical. Nothing substitutes a
reference automatically, no reviewed limit is involved, and no tolerance was widened.

One consequence is worth stating. While the n4m C++ pipeline was the canonical reference of these scopes, the matrix
displayed the exact comparison of the portable pipeline with it (tolerance 0). With an external canonical reference the
displayed comparison is the one against that reference at the field tolerance the staged scope already declared for its
external comparison (`1e-8` on `decision_scores`, unchanged), and the exact C++ pipeline comparison stays in the case
(`cppNative.bindingComparison`, tolerance 0, difference 0). The strict gate reads the same data in both cases.

## Limits

* Two scopes only: 3 classes, 10 features, 75 and 66 calibration rows, `k = 2` and `k = 1`, `lambda = 1e-4`.
* The mgcv configuration was fixed by an exploratory probe before the final archives (default `scalePenalty` 0.185,
  `scalePenalty = FALSE` 3.0e-8 and 4.4e-7, with `epsilon = 1e-14` 1.3e-12 and 2.9e-12). Fits on random 2/3 subsets can stall
  at up to 7.7e-9 in the score equations; the archived full-calibration fits satisfy the `1e-11` guard.
* The agreement says the two formulations coincide here to about `1e-12`. It does not make R and the Methods library
  interchangeable in general.

## Reproduce

`benchmarks/cross_binding/run_classification_reference_chain.py` seals the chain for every staged case,
`run_matched_classification_cpp --reference-chain` measures the direct C++ CLI against it, `adopt_reference_chain.py` writes
the preview that uses it, and `run_cpp_pipeline_reference --kind classification` measures the C++ pipeline.
