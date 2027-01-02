# `filter_quality` — Rule-based row-level spectral quality filter

_Group_: **Sample / feature filters** · _C ABI_: `n4m_outlier_detection_spectral_quality_*`

## Description

Stateless row-level spectrum quality filter.

## Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `max_nan_ratio` | `double` | `0.1` | Largest allowable fraction of missing bands in a row. Minimum `0.0`. Maximum `1.0`. |
| `max_zero_ratio` | `double` | `0.5` | Largest allowable fraction of exactly zero intensities. Minimum `0.0`. Maximum `1.0`. |
| `min_variance` | `double` | `1e-08` | Smallest allowable within-row population variance in squared intensity units. Minimum `0.0`. |
| `max_value` | `double` | `NaN` | Optional upper bound on the intensities of an accepted spectrum. |
| `min_value` | `double` | `NaN` | Optional lower bound on the intensities of an accepted spectrum. |
| `check_inf` | `bool` | `true` | Does not change which rows pass. A row with an infinite intensity has no defined variance, so the variance check rejects it in every case. |
| `diagnostics` | `bool` | `false` | Return row-wise pass indicators for missing values, infinity, zeros, variance and both limits. |

A parameter that a call leaves unset (`None` in Python, `NULL` in R) takes the default of this table.

## API and bindings

**C ABI:** [`n4m_outlier_detection_spectral_quality_apply`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/outlier_detection.h#L93) · [`n4m_outlier_detection_spectral_quality_create`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/outlier_detection.h#L84) · [`n4m_outlier_detection_spectral_quality_destroy`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/outlier_detection.h#L91). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`SpectralQualityFilter(*, max_nan_ratio=0.1, max_zero_ratio=0.5, min_variance=1e-08, max_value=None, min_value=None, check_inf=True, diagnostics=False)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L3817).

```python
from n4m.roles import SpectralQualityFilter

model = SpectralQualityFilter()
model.fit(X_train)
keep = model.get_mask(X_train)
```

Use one sample per row. A true value keeps that training row.

**R (source-verified):** [`n4m_spectral_quality(max_nan_ratio = 0.1, max_zero_ratio = 0.5, min_variance = 1e-08, max_value = NULL, min_value = NULL, check_inf = TRUE, diagnostics = FALSE)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L1209).

```r
library(n4m)
spec <- n4m_spectral_quality()
fit <- n4m_estimator_fit(spec, X_train)
keep <- n4m_sample_mask(fit, X_train)
```

Use training spectra only.

**MATLAB / Octave (source-verified):** [`n4m.RolePipeline(steps, featureNames, options)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/RolePipeline.m).

```matlab
addpath('bindings/matlab');
step = struct('method_id', 'filters.spectral_quality');
model = n4m.RolePipeline({step});
model.fit(X_train, []);
keep = model.fitKeepMask();
model.close();
```

Use training spectra only.

**JavaScript / WASM (source-verified):** [`SpectralQualityFilter.fit(X_train)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L4033).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const model = new n4m.SpectralQualityFilter();
let keep;
try {
  model.fit(X_train);
  keep = model.getMask(X_train);
} finally {
  model.dispose();
}
```

Use matrices with rows, cols and a row-major Float64Array named data. Use one sample per row. A true value keeps that training row.

**Rust (source-verified):** [`n4m::roles::Estimator::new`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/rust/n4m/src/roles.rs).

```rust
use n4m::Context;
use n4m::roles::{Estimator, FitInputs};

let ctx = Context::new()?;
let id = "filters.spectral_quality";
let inputs = FitInputs::new(x);
let mut model = Estimator::new(&ctx, id, None)?;
model.fit(&ctx, &inputs)?;
let keep = model.apply_mask(&ctx, x, None)?;
```

Represent matrices with n4m::MatrixRef. x contains one sample per row.

## Explanations

### Bibliographic source

No canonical paper defines this conjunction of data-quality checks. It is an explicit internal quality-control rule set whose thresholds are user policy.

### Mathematical principle

A row is kept only if every enabled rule passes: NaN fraction $\le$ `max_nan_ratio`; no infinity when `check_inf`; exact-zero fraction $\le$ `max_zero_ratio`; NaN-aware population variance $\ge$ `min_variance`; and optional finite extrema within `min_value`/`max_value`. Fit is an idempotent no-op.

### Appropriate uses

Rejecting empty, flat, non-finite, saturated, or out-of-range acquisitions before modeling.

### Limits and validation

The default minimum variance of $10^{-8}$ requires a population standard deviation of at least $10^{-4}$ across nonmissing channels. Lower `min_variance` for small signals such as absorbance derivatives.

### Implementation

Python role API `n4m.outlier_detection.SpectralQualityFilter`; ABI 2 family `n4m_outlier_detection_spectral_quality_{create,apply,destroy}`.

The ABI-2 implementation is the `n4m_outlier_detection_spectral_quality_*` lifecycle in libn4m.

### Sources and provenance

https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/filters/spectral_quality.h

## Qualification

The primary reference uses NumPy nanvar/nanmin/nanmax (composed stock primitives).

A constant row fails a positive variance minimum. Inclusive variance, range and zero-fraction cutoffs allow exact equality.

Exact discrete results and the declared floating-point budget.
`bindings/python/tests/test_s17b_analytic_witnesses.py:test_spectral_quality_variance_cutoff_is_inclusive`


---

_See also_: [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)