# `mb_pls` — Multi-block PLS (Westerhuis 1998)

_Group_: **Multi-block / cross-modal** · _Registry tolerance_: `1e-08`

## Description

MB-PLS with equal block scores

> **Registry note** — Strict parity uses the NumPy reference for centered, equal-block-score MB-PLS. Python mbpls and the R packages use separately weighted block score profiles.

### Parameters

| Name | Type | Default | Notes |
|------|------|---------|-------|
| `n_components` | `int` | `3` | registry benchmark cell value |
| `n_blocks` | `int` | `3` | registry benchmark cell value |
| `standardized` | `bool` | `False` | registry benchmark cell value |

## Explanations

### Bibliographic source

Westerhuis, J. A., Kourti, T. & MacGregor, J. F. (1998). *Analysis of multiblock and hierarchical PCA and PLS models*. Journal of Chemometrics 12(5), 301–321. Verified primary link: [https://doi.org/10.1002/(SICI)1099-128X(199809/10)12:5%3C301::AID-CEM515%3E3.0.CO;2-S](https://doi.org/10.1002/(SICI)1099-128X(199809/10)12:5%3C301::AID-CEM515%3E3.0.CO;2-S).

### Mathematical principle

When predictors come from several distinct sources — NIR, MIR, Raman, process tags, lab assays — concatenating them into one wide matrix lets the block with the most variance dominate. Multi-block PLS instead **block-scales** each $\mathbf{X}_b$ so blocks contribute proportionally to their information content rather than their dimensionality.

Formally, each block is centred and autoscaled, then scaled by $1 / \sqrt{p_b}$ so its total variance is unit-normalised. PLS then runs on the concatenated $[\mathbf{X}_1, \ldots, \mathbf{X}_B]$ with optional per-block weights. Block-level *importance* statistics (block-VIP, block-RMSE) are recovered from the loadings by restriction to each block's columns.

Compared to plain concatenation, MB-PLS gives interpretable per-block contributions and is the standard approach in process spectroscopy.

### Appropriate uses

Joint calibration from explicitly defined predictor blocks such as instruments, spectral ranges, or sensor families.

### Limits and validation

Block scaling determines influence; concatenation-compatible outputs should not be interpreted as proving block-specific causality.

### Implementation

`n4m_estimators_mb_pls_fit` — requires a `block_sizes` integer vector summing to $p$. The C ABI materialises the intercept directly (no separate $\bar{\mathbf{y}}$ key) because the block scaling changes the centring semantics. The standardized SIMPLS profile uses [R `multiblock::mbpls`](https://cran.r-project.org/web/packages/multiblock/refman/multiblock.html) with `scale=TRUE`, `blockScale='sqrtnvar'` and `method='simpls'`. The equal-block-score profile uses an independent NumPy reconstruction. The other R and Python profiles report their measured differences in the benchmark table.

### Sources and provenance

Current implementation: [cpp/src/core/extra_pls.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/extra_pls.cpp).


### API and bindings

**C ABI (ABI 2):** [`n4m_estimators_mb_pls_fit`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/estimators/multiblock.h#L127). Use the linked public header for the exact signature, configuration, and result handles.

**Python:** no current AST-verified public `n4m` re-export was found for this method. The linked C ABI above is the documented surface in this checkout.

**R (source-verified):** [`mb_pls(formula, data, ncomp = 2L, block_sizes, na.action = stats::na.omit)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/sklearn_methods.R).

The source signature has additional required inputs, so no example call is fabricated.

**MATLAB / Octave (source-verified):** [`mb_pls(X, Y, n_components, block_sizes)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/mb_pls.m).

The source signature has additional required inputs, so no example call is fabricated.

**Registry parity references** 📐

:::{card}
:class-card: external-refs

- 📐 **`ref.python_mbpls`** (python · mbpls) — `mbpls` 1.0.4 · diagnostic comparison — Python mbpls 1.0.4 uses regression-derived superweights on centered, unscaled blocks.

- 📐 **`ref.python_numpy`** (python · python) — `numpy` 1.26.4 · strict (rmse_rel ≤ 1e-08) — An independent NumPy reconstruction using sequential orthogonal projections and equally weighted, block-normalized score directions.

- 📐 **`ref.r_ade4`** (R · ade4_uniform) — `ade4` 1.7-24 · diagnostic comparison — R ade4::mbpls(option='uniform', scale=FALSE), with covariance-derived block scores.

- 📐 **`ref.r_mbanalysis`** (R · mbanalysis_unscaled) — `MBAnalysis` 2.1.1 · diagnostic comparison — R MBAnalysis::MBPLS(scale=FALSE, scale.block=FALSE, scale.Y=FALSE).

- 📐 **`ref.r_multiblock`** (R · multiblock_unscaled) — `multiblock` 0.8.10 · diagnostic comparison — R multiblock::mbpls with calibration-only centering and scaling. The fitted coefficients predict on the explicitly transformed query blocks.

:::

### Benchmarks

_This source page has no benchmark results. Qualified documentation builds add the recorded scenarios here._

---

_See also_: [benchmark overview](../benchmarks/overview.md) · [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)