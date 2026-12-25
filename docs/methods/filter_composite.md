# `filter_composite` — Boolean composition of sample keep masks

_Group_: **Sample / feature filters** · _C ABI_: `n4m_outlier_detection_composite_*`

## Description

Boolean composition of leverage and quality filters.

## Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `mode` | `enum` | `"any"` | Require every enabled detector to pass a spectrum, or accept a spectrum passing at least one. Values are `any`, `all`. |
| `with_leverage` | `bool` | `true` | Apply the leverage acceptance rule to the spectra. |
| `leverage_method` | `enum` | `"hat"` | Use the original predictor design or a reduced score space to measure leverage. Values are `hat`, `pca`. |
| `leverage_threshold_multiplier` | `double` | `2.0` | Multiplier on the leverage reference level defining a row flag. |
| `leverage_absolute_threshold` | `double` | `NaN` | Override the calibrated leverage reference cutoff with a fixed cutoff. |
| `leverage_n_components` | `int` | `0` | Number of scores used for leverage when using a PCA representation. Minimum `0`. |
| `leverage_center` | `bool` | `true` | Subtract the calibration mean before estimating leverage. |
| `with_quality` | `bool` | `true` | Apply the row-level spectral quality acceptance rules. |
| `quality_max_nan_ratio` | `double` | `0.1` | Largest allowable fraction of missing bands in a row. Minimum `0.0`. Maximum `1.0`. |
| `quality_max_zero_ratio` | `double` | `0.5` | Largest allowable fraction of exactly zero intensities. Minimum `0.0`. Maximum `1.0`. |
| `quality_min_variance` | `double` | `1e-08` | Smallest allowable within-row population variance in squared intensity units. Minimum `0.0`. |
| `quality_max_value` | `double` | `NaN` | Optional upper bound on the intensities of an accepted spectrum. |
| `quality_min_value` | `double` | `NaN` | Optional lower bound on the intensities of an accepted spectrum. |
| `quality_check_inf` | `bool` | `true` | Does not change which rows pass. A row with an infinite intensity has no defined variance, so the variance check rejects it in every case. |

A parameter that a call leaves unset (`None` in Python, `NULL` in R) takes the default of this table.

## API and bindings

**C ABI (ABI 2):** [`n4m_outlier_detection_composite_add_leverage`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/outlier_detection.h#L109) · [`n4m_outlier_detection_composite_add_quality`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/outlier_detection.h#L112) · [`n4m_outlier_detection_composite_apply`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/outlier_detection.h#L115) · [`n4m_outlier_detection_composite_create`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/outlier_detection.h#L105) · [`n4m_outlier_detection_composite_destroy`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/outlier_detection.h#L107). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`Composite(*, mode='any', with_leverage=True, leverage_method='hat', leverage_threshold_multiplier=2, leverage_absolute_threshold=None, leverage_n_components=0, leverage_center=True, with_quality=True, quality_max_nan_ratio=0.1, quality_max_zero_ratio=0.5, quality_min_variance=1e-08, quality_max_value=None, quality_min_value=None, quality_check_inf=True)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L3366).

```python
from n4m.roles import Composite

model = Composite()
model.fit(X_train)
keep = model.get_mask(X_train)
```

Use one sample per row. A true value keeps that training row.

**R (source-verified):** [`n4m_composite(mode = "any", with_leverage = TRUE, leverage_method = "hat", leverage_threshold_multiplier = 2.0, leverage_absolute_threshold = NULL, leverage_n_components = 0L, leverage_center = TRUE, with_quality = TRUE, quality_max_nan_ratio = 0.1, quality_max_zero_ratio = 0.5, quality_min_variance = 1e-08, quality_max_value = NULL, quality_min_value = NULL, quality_check_inf = TRUE)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L1125).

```r
library(n4m)
spec <- n4m_composite()
fit <- n4m_estimator_fit(spec, X_train)
keep <- n4m_sample_mask(fit, X_train)
```

Use training spectra only.

**MATLAB / Octave (source-verified):** [`n4m.RolePipeline(steps, featureNames, options)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/RolePipeline.m).

```matlab
addpath('bindings/matlab');
step = struct('method_id', 'filters.composite');
model = n4m.RolePipeline({step});
model.fit(X_train, []);
keep = model.fitKeepMask();
model.close();
```

Use training spectra only.

**JavaScript / WASM (source-verified):** [`Composite.fit(X_train)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L3671).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const model = new n4m.Composite();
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
let id = "filters.composite";
let inputs = FitInputs::new(x);
let mut model = Estimator::new(&ctx, id, None)?;
model.fit(&ctx, &inputs)?;
let keep = model.apply_mask(&ctx, x, None)?;
```

Represent matrices with n4m::MatrixRef. x contains one sample per row.

## Explanations

### Bibliographic source

No paper canonically defines this composition wrapper. Boolean aggregation of precomputed masks is an implementation utility, not a new outlier-detection algorithm.

### Mathematical principle

Each child filter computes a binary keep mask. Mode `all` keeps row i iff every child keeps it ($m_i=\bigwedge_km_{ki}$); mode `any` keeps it iff at least one child does ($m_i=\bigvee_km_{ki}$). An empty child list keeps every row.

### Appropriate uses

Combining independent leverage and spectral-quality policies into one reproducible decision.

### Limits and validation

The current Python wrapper accepts only `HighLeverageFilter` and `SpectralQualityFilter` children. “any” is permissive for keep masks, whereas “all” is restrictive; this is easy to invert mentally.

### Implementation

Python role API `n4m.outlier_detection.CompositeFilter`; ABI 2 family `n4m_outlier_detection_composite_{create,add_leverage,add_quality,apply,destroy}`.

The ABI-2 implementation is the `n4m_outlier_detection_composite_*` lifecycle in libn4m.

### Sources and provenance

https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/filters/composite.h

## Qualification

The primary reference uses NumPy SVD leverage, spectral quality and Boolean masks (composed stock primitives).

The four Boolean keep combinations verify that any rejection intersects the keep masks, and all rejection takes their union.

Exact discrete results and the declared floating-point budget.
`bindings/python/tests/test_composite_filter_binding.py:test_composite_filters_shared_closed_form_fixture`


---

_See also_: [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)