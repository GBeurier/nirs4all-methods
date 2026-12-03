# `mb_pls_standardized_simpls` — MB-PLS with standardized SIMPLS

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

### Implementation

Native libn4m implementation through the generic role `models.multiblock.mb_pls_standardized_simpls`.


### API and bindings

**C ABI:** no standalone exported symbol is declared for this method.

**Python (verified public re-export):**

```python
from n4m.roles import MBPLSStandardizedSIMPLS
```

Source signature: `MBPLSStandardizedSIMPLS(*, n_components = 2)` ([`n4m/roles/_generated.py`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L2654)).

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

- 📐 **`ref.r_multiblock`** (R · r) — `multiblock` 0.8.10 · strict (rmse_rel ≤ 1e-08) — R multiblock::mbpls with calibration-only centering and scaling. The fitted coefficients predict on the explicitly transformed query blocks.

:::

### Benchmarks

_This source page has no benchmark results. Qualified documentation builds add the recorded scenarios here._

---

_See also_: [benchmark overview](../benchmarks/overview.md) · [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)