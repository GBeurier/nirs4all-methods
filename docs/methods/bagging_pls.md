# `bagging_pls` — Bagging PLS

_Group_: **Ensemble** · _Registry tolerance_: `1e-06`

## Description

Bagging PLS (§20)

> **Registry note** — Strict comparisons use the same portable draws and global centering. Stock scikit-learn BaggingRegressor uses different draws and remains a diagnostic.

### Parameters

| Name | Type | Default | Notes |
|------|------|---------|-------|
| `n_components` | `int` | `4` | registry benchmark cell value |
| `n_estimators` | `int` | `10` | registry benchmark cell value |
| `seed` | `int` | `42` | registry benchmark cell value |

## Explanations

### Bibliographic source

Breiman, L. (1996). *Bagging predictors*. Machine Learning 24(2), 123–140. — adapted for PLS by various chemometric authors. Verified primary link: [https://doi.org/10.1023/A:1018054314350](https://doi.org/10.1023/A:1018054314350).

### Mathematical principle

Bootstrap aggregating draws $B$ bootstrap samples $\{(\mathbf{X}^{(b)}, \mathbf{y}^{(b)})\}_{b=1}^{B}$ from the calibration set (sampling with replacement, $n$ rows each), fits a PLS model on each, and averages the predictions: $\hat{y}_{\mathrm{bag}}(\mathbf{x}) = \frac{1}{B}\sum_b \hat{y}^{(b)}(\mathbf{x})$.

PLS is a high-bias / low-variance learner, so bagging rarely beats a single well-tuned PLS in pure RMSE. Its real value is **inferential**: the bootstrap distribution of coefficients gives non-parametric standard errors and confidence intervals that are otherwise inaccessible. The per-bag $\mathbf{B}^{(b)}$ matrices form an empirical distribution from which posterior intervals on each feature's contribution can be read off.

Computational cost: $B$ times a single fit, embarrassingly parallel. Use $B \in [50, 500]$ depending on how stable the CIs need to be.

### Appropriate uses

Reducing variance by averaging PLS models fitted to bootstrap samples.

### Limits and validation

Bootstrap averaging does not correct systematic bias, and training cost grows with the number of estimators. X and Y are centred once on the training means and the members are fitted on the bootstrap rows of the centred data without recentring, whereas Breiman's bagging refits the whole learner, centring included, on each bootstrap sample.

Reference implementations and parity. Primary reference: R `pls::simpls.fit` 2.8.5 applied to the globally centred bootstrap rows (composed from a published SIMPLS primitive). The bootstrap rows are recorded from scikit-learn `BaggingRegressor` (`RandomState.randint(0, n, n)` per member) and replayed through the `draws` input: 2 cells (30x12 with 10 members, 45x20 with 25 members, 9 held-out rows) agree to 6.9e-15 absolute, inside $|a-b|\le10^{-12}+10^{-10}|b|$. Secondary reference: scikit-learn 1.9.1 `BaggingRegressor(PLSRegression(scale=False))` on the same rows, status known divergence: it recentres every member on its bootstrap sample, and held-out predictions differ by up to 1.8e-2 (a per-member-centred PLS on the recorded rows reproduces it to 2.2e-16). Re-run: `python -m benchmarks.cross_binding.qualify_draws_published --library build/dev-release/cpp/src/libn4m.so --out <dir> --only models.ensembles.bagging_pls`.

### Implementation

`n4m_ensemble_bagging_pls_fit`. Centers the training data once, then fits SIMPLS members on bootstrap rows of the centered data without recentering. Seeded rows come from a portable mt19937_64 stream; the optional `draws` input replaces them with one record of $n$ row indices per member (the values of scikit-learn BaggingRegressor's `RandomState.randint(0, n, n)`).

### Sources and provenance

Current implementation: [cpp/src/core/extra_pls.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/extra_pls.cpp).


### API and bindings

**C ABI (ABI 2):** [`n4m_ensemble_bagging_pls_fit`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/ensemble.h#L116). Use the linked public header for the exact signature, configuration, and result handles.

**Python:** no current AST-verified public `n4m` re-export was found for this method. The linked C ABI above is the documented surface in this checkout.

**R (source-verified):** [`bagging_pls(formula, data, ncomp = 2L, n_estimators = 50L, seed = 0L, na.action = stats::na.omit)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/sklearn_extra.R).

The source signature has additional required inputs, so no example call is fabricated.

**MATLAB / Octave (source-verified):** [`bagging_pls(X, Y, n_components, n_estimators, seed)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/bagging_pls.m).

The source signature has additional required inputs, so no example call is fabricated.

**Registry parity references** 📐

:::{card}
:class-card: external-refs

- 📐 **`ref.python_scikit_learn`** (python · python) — `scikit-learn` 1.4.2 · strict (rmse_rel ≤ 1e-06) — Matched portable row or feature draws and global centering. Symmetric training rows enforce zero centering in PLSRegression.

- 📐 **`ref.python_scikit_learn_baggingregressor`** (python · stock_bagging) — `scikit-learn BaggingRegressor` 1.4.2 · diagnostic comparison — Stock BaggingRegressor with the library's bootstrap draws and per-member centering is a distinct diagnostic comparison.

- 📐 **`ref.r_pls`** (R · r) — `pls` 2.8.5 · strict (rmse_rel ≤ 1e-06) — R pls::simpls.fit fits each globally centered bootstrap or feature subspace without recentering. Portable draws match the native seed and ensemble recipe.

:::

### Benchmarks

_This source page has no benchmark results. Qualified documentation builds add the recorded scenarios here._

---

_See also_: [benchmark overview](../benchmarks/overview.md) · [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)