# `random_subspace_pls` — Random-subspace PLS

_Group_: **Ensemble** · _Registry tolerance_: `1e-06`

## Description

Random-subspace PLS (§20)

> **Registry note** — Strict comparisons use the same portable draws and global centering. Stock scikit-learn BaggingRegressor uses different draws and remains a diagnostic.

### Parameters

| Name | Type | Default | Notes |
|------|------|---------|-------|
| `n_components` | `int` | `4` | registry benchmark cell value |
| `n_estimators` | `int` | `10` | registry benchmark cell value |
| `features_per_subspace` | `int` | `20` | registry benchmark cell value |
| `seed` | `int` | `42` | registry benchmark cell value |

## Explanations

### Bibliographic source

Ho, T. K. (1998). *The random subspace method for constructing decision forests*. IEEE TPAMI 20(8), 832–844. — adapted for PLS regressors. Verified primary link: [https://doi.org/10.1109/34.709601](https://doi.org/10.1109/34.709601).

### Mathematical principle

Each ensemble member fits PLS on a random subset of $m \ll p$ features. Compared to bagging (which randomises rows), random subspaces randomise **columns**, which is a much stronger variance-reduction mechanism for high-dimensional collinear data like NIR spectra: different subsets pick up different bands of the spectrum, and averaging across them smooths out band-specific noise.

Variance per member is higher than a full-feature PLS (less information per fit), but the ensemble average outperforms a single fit when the underlying truth is spread across many weakly-correlated features. Choosing $m \approx \sqrt{p}$ is a Breiman-style default; for spectra a more informed choice respects band widths.

Note that prediction on a new sample requires evaluating every member on **its own subset** of features, so the feature-index map must be stored per member.

### Appropriate uses

Ensembling PLS fits across random wavelength subsets to reduce dependence on any one correlated region.

### Limits and validation

Small subspaces can omit important bands and large ensembles increase fitting cost; the random seed affects the selected subsets.

### Implementation

`n4m_ensemble_random_subspace_pls_fit`. Independent scikit-learn PLS1 and R SIMPLS compare the same portable feature draws.

### Sources and provenance

Current implementation: [cpp/src/core/extra_pls.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/extra_pls.cpp).


### API and bindings

**C ABI (ABI 2):** [`n4m_ensemble_random_subspace_pls_fit`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/ensemble.h#L144). Use the linked public header for the exact signature, configuration, and result handles.

**Python:** no current AST-verified public `n4m` re-export was found for this method. The linked C ABI above is the documented surface in this checkout.

**R (source-verified):** [`random_subspace_pls(formula, data, ncomp = 2L, n_estimators = 50L, features_per_subspace = 10L, seed = 0L, na.action = stats::na.omit)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/sklearn_extra.R).

The source signature has additional required inputs, so no example call is fabricated.

**MATLAB / Octave (source-verified):** [`random_subspace_pls(X, Y, n_components, n_estimators, ... features_per_subspace, seed)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/random_subspace_pls.m).

The source signature has additional required inputs, so no example call is fabricated.

**Registry parity references** 📐

:::{card}
:class-card: external-refs

- 📐 **`ref.python_scikit_learn`** (python · python) — `scikit-learn` 1.4.2 · strict (rmse_rel ≤ 1e-06) — Matched portable row or feature draws and global centering. Symmetric training rows enforce zero centering in PLSRegression.

- 📐 **`ref.python_scikit_learn_baggingregressor`** (python · stock_bagging) — `scikit-learn BaggingRegressor` 1.4.2 · diagnostic comparison — Stock BaggingRegressor with full sample rows and the library's feature draws is a distinct diagnostic comparison.

- 📐 **`ref.r_pls`** (R · r) — `pls` 2.8.5 · strict (rmse_rel ≤ 1e-06) — R pls::simpls.fit fits each globally centered bootstrap or feature subspace without recentering. Portable draws match the native seed and ensemble recipe.

:::

### Benchmarks

_This source page has no benchmark results. Qualified documentation builds add the recorded scenarios here._

---

_See also_: [benchmark overview](../benchmarks/overview.md) · [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)