# `mb_pls` — Multi-block PLS (Westerhuis 1998)

_Group_: **Multi-block / cross-modal** · _Registry tolerance_: `1e-08`

## Description

MB-PLS with equal block scores

> **Registry note** — The portable C++ implementation is the common baseline for the equal-block-score profile. An independent NumPy reconstruction checks its equations. R multiblock::mbpls 0.8.10 in unscaled SIMPLS mode uses different block weights and is reported as an external comparison.

### Parameters

| Name | Type | Default | Notes |
|------|------|---------|-------|
| `n_components` | `—` | `2` | current public binding signature |
| `n_blocks` | `int` | `3` | registry benchmark cell value |
| `standardized` | `bool` | `False` | registry benchmark cell value |

## Explanations

### Bibliographic source

Westerhuis, J. A., Kourti, T. & MacGregor, J. F. (1998). *Analysis of multiblock and hierarchical PCA and PLS models*. Journal of Chemometrics 12(5), 301–321. Verified primary link: [https://doi.org/10.1002/(SICI)1099-128X(199809/10)12:5%3C301::AID-CEM515%3E3.0.CO;2-S](https://doi.org/10.1002/(SICI)1099-128X(199809/10)12:5%3C301::AID-CEM515%3E3.0.CO;2-S).

### Mathematical principle

Center the predictors and responses on calibration rows. For each component, normalize each block direction derived from covariance with the first residual response, then concatenate the directions. The normalized joint score determines the predictor and response loadings and deflates both residual matrices.

### Appropriate uses

Joint calibration from explicitly defined predictor blocks such as instruments, spectral ranges, or sensor families.

### Limits and validation

Block scaling determines influence; concatenation-compatible outputs should not be interpreted as proving block-specific causality.

### Implementation

The generic `models.multiblock.mb_pls` role uses the equal-block-score profile of `n4m_estimators_mb_pls_fit`. Supply ordered block widths that sum to the feature count. The fitted affine predictor keeps the calibration intercept. An independent NumPy reconstruction checks the equations. The R comparison uses the unscaled SIMPLS profile of `multiblock::mbpls`. Its covariance-based block scores can differ from equal block scores. [Standardized MB-PLS](mb_pls_standardized_simpls.md)

The SDK comparisons use the portable C++ prediction as their common basis. The R SDK runs unscaled `multiblock::mbpls`, `MBAnalysis::MBPLS` and `ade4::mbpls` on the same recorded calibration rows and held-out samples. Each archive contains the library call, version, block widths and component count. The differences measure alternative block weighting rules. The independent NumPy reconstruction remains a separate scientific check.

### Sources and provenance

Current implementation: [cpp/src/core/mb_pls.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/mb_pls.cpp).


### API and bindings

**C ABI (ABI 2):** [`n4m_estimators_mb_pls_fit`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/estimators/multiblock.h#L127). Use the linked public header for the exact signature, configuration, and result handles.

**Python (verified public re-export):**

```python
from n4m.roles import MBPLS
```

Source signature: `MBPLS(*, n_components = 2)` ([`n4m/roles/_generated.py`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L3169)).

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