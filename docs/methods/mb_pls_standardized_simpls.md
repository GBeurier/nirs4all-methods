# `mb_pls_standardized_simpls` — Multi-block PLS with standardized SIMPLS

_Group_: **Multi-block / cross-modal** · _Registry tolerance_: `1e-08`

## Description

MB-PLS with standardized SIMPLS

> **Registry note** — Center and standardize columns, divide blocks by sqrt(width), then fit SIMPLS. The other packages fit their own profiles to the same inputs for comparison.

### Parameters

| Name | Type | Default | Notes |
|------|------|---------|-------|
| `n_components` | `—` | `2` | current public binding signature |
| `n_blocks` | `int` | `3` | registry benchmark cell value |
| `standardized` | `bool` | `True` | registry benchmark cell value |

## Explanations

### Bibliographic source

Westerhuis, J. A., Kourti, T. & MacGregor, J. F. (1998). *Analysis of multiblock and hierarchical PCA and PLS models*. Journal of Chemometrics 12(5), 301–321. Verified primary link: [https://doi.org/10.1002/(SICI)1099-128X(199809/10)12:5%3C301::AID-CEM515%3E3.0.CO;2-S](https://doi.org/10.1002/(SICI)1099-128X(199809/10)12:5%3C301::AID-CEM515%3E3.0.CO;2-S).

### Mathematical principle

Center and standardize each predictor column on the calibration rows. Divide each block by the square root of its feature count, concatenate the blocks and fit SIMPLS. Use the same calibration transformation for every prediction batch.

### Appropriate uses

Joint calibration with blocks of different widths and units, such as spectral ranges or different instruments. Use fixed, explicitly declared feature order and block widths.

### Limits and validation

Preserve the block partition and calibration fit scope. The component count depends on calibration rank. A match with this profile does not establish equivalence to other MB-PLS weighting or deflation rules.

### Implementation

The generic `models.multiblock.mb_pls_standardized_simpls` role uses `n4m_estimators_mb_pls_fit` with predictor scaling and the SIMPLS solver. It stores an affine predictor in the original feature coordinates. The independent R comparison uses `multiblock::mbpls` with `scale=TRUE`, `blockScale='sqrtnvar'` and `method='simpls'`.

The SDK comparisons configure `MBAnalysis::MBPLS` with column and block scaling and `ade4::mbpls` with column scaling and uniform block inertia. Each archived recipe records the exact call and the block widths for a calibration refit and held-out prediction. The comparison table reports their measured differences from `multiblock::mbpls`.

### Sources and provenance

https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/mb_pls.cpp


### API and bindings

**C ABI:** no standalone exported symbol is declared for this method.

**Python (verified public re-export):**

```python
from n4m.roles import MBPLSStandardizedSIMPLS
```

Source signature: `MBPLSStandardizedSIMPLS(*, n_components = 2)` ([`n4m/roles/_generated.py`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L3188)).

**R (source-verified):** [`n4m_mb_pls_standardized_simpls(n_components = 2L)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R).

```r
library(n4m)
result <- n4m_mb_pls_standardized_simpls()
```

**MATLAB / Octave:** no current source-verified entry point was found for this catalog method.

**Registry parity references** 📐

:::{card}
:class-card: external-refs

- 📐 **`ref.python_mbpls`** (python · mbpls) — `mbpls` 1.0.4 · diagnostic comparison — Python mbpls 1.0.4 uses regression-derived superweights on centered, unscaled blocks.

- 📐 **`ref.r_ade4`** (R · ade4_uniform) — `ade4` 1.7-24 · diagnostic comparison — R ade4::mbpls(option='uniform', scale=FALSE), with covariance-derived block scores.

- 📐 **`ref.r_mbanalysis`** (R · mbanalysis_unscaled) — `MBAnalysis` 2.1.1 · diagnostic comparison — R MBAnalysis::MBPLS(scale=FALSE, scale.block=FALSE, scale.Y=FALSE).

- 📐 **`ref.r_multiblock`** (R · r) — `multiblock` 0.8.10 · strict (rmse_rel ≤ 1e-08) — R multiblock::mbpls with calibration-only centering and scaling: blocks divided by sqrt(width) (blockScale='sqrtnvar'); the unscaled profile keeps the package defaults (scale=FALSE, pls::plsr kernelpls), the standardized profile uses scale=TRUE and method='simpls'. The fitted coefficients predict on the explicitly transformed query blocks.

:::

### Benchmarks

_This source page has no benchmark results. Qualified documentation builds add the recorded scenarios here._

---

_See also_: [benchmark overview](../benchmarks/overview.md) · [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)