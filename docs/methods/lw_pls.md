# `lw_pls` — Locally-Weighted PLS (LW-PLS)

_Group_: **Nonlinear / local** · _Registry tolerance_: `1e-08`

## Description

LW-PLS — Locally-weighted PLS

> **Registry note** — Strict parity uses scikit-learn PLSRegression on the query-local, distance-weighted designs. The k-NN cutoff variant is available via cfg.solver = SIMPLS.

### Parameters

| Name | Type | Default | Notes |
|------|------|---------|-------|
| `n_components` | `int` | `3` | registry benchmark cell value |
| `n_neighbors` | `int` | `30` | registry benchmark cell value |

## Explanations

### Bibliographic source

Centner, V. & Massart, D. L. (1998). *Optimization in locally weighted regression*. Analytical Chemistry 70(19), 4206--4211. DOI [10.1021/ac980208r](https://doi.org/10.1021/ac980208r).

### Mathematical principle

Instead of fitting a single global PLS, LW-PLS refits a *per-prediction-point* local PLS using only the $k$-nearest calibration samples (in $\mathbf{X}$-space distance). This adapts the model to the local geometry around each query point and is effective on calibration sets that span heterogeneous regimes (e.g. a single instrument calibrated across several product classes).

The neighbourhood weight typically combines distance (Gaussian or tricube kernel on the Euclidean / Mahalanobis distance) with the inverse residual variance from a preliminary global fit. The local PLS uses few components (typically 2–4) because the neighbourhood is small.

Prediction cost is $O(n)$ for the neighbour search plus $O(k_{\mathrm{nn}} \cdot p \cdot k_{\mathrm{pls}})$ for the local fit, per query. KD-tree / ball-tree indices accelerate the neighbour search; pls4all uses an exhaustive scan because $p \gg n$ defeats most spatial indices for NIR data anyway.

### Appropriate uses

Local nonlinear calibration where each query is well represented by nearby calibration samples.

### Limits and validation

A separate weighted model is fitted per query; distance scaling, bandwidth, and poor neighbourhood coverage can dominate predictions.

### Implementation

`n4m_estimators_lw_pls_fit` supports Gaussian-weighted regression and a nearest-neighbor regression mode.

The weighted-mode reference is `lwpls::lwpls_fit` 0.3.0 on R 4.3.3. The four single-response scenarios cover
tall normal and wide Student-t designs with one and two components. The R fit uses every calibration row,
Euclidean distances, `localization = max(1, n_neighbors / 2)`, and disables global scaling, robust weighting,
and sparsity. The direct and nirs4all SDK runs use the same calibration and held-out rows. The scikit-learn
PLSRegression fit with query-local conditioning remains an adapted control. The nearest-neighbor mode
requires its own qualification. [Package reference](https://cran.r-project.org/web/packages/lwpls/refman/lwpls.html)

### Sources and provenance

Current implementation: [cpp/src/core/extra_pls.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/extra_pls.cpp).


### API and bindings

**C ABI (ABI 2):** [`n4m_estimators_lw_pls_fit`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/estimators/regression.h#L344). Use the linked public header for the exact signature, configuration, and result handles.

**Python:** no current AST-verified public `n4m` re-export was found for this method. The linked C ABI above is the documented surface in this checkout.

**R (source-verified):** [`lw_pls_fit(X, Y, n_components, n_neighbors = 30L)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/methods_extra.R).

The source signature has additional required inputs, so no example call is fabricated.

**MATLAB / Octave (source-verified):** [`lw_pls(X, Y, n_components, n_neighbors)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/lw_pls.m).

The source signature has additional required inputs, so no example call is fabricated.

**Registry parity references** 📐

:::{card}
:class-card: external-refs

- 📐 **`ref.python_scikit_learn`** (python · python) — `scikit-learn` 1.4.2 · strict (rmse_rel ≤ 1e-08) — Query-local weighted centering and square-root row scaling, followed by scikit-learn PLSRegression for each response.

:::

### Benchmarks

_This source page has no benchmark results. Qualified documentation builds add the recorded scenarios here._

---

_See also_: [benchmark overview](../benchmarks/overview.md) · [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)
