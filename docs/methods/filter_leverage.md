# `filter_leverage` — Hat-matrix or PCA-score leverage filter

_Group_: **Sample / feature filters** · _C ABI_: `n4m_outlier_detection_high_leverage_*`

## Description

Hat-matrix or PCA score-space leverage filter.

## Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `method` | `enum` | `"hat"` | Measure leverage with the hat matrix or from retained principal component scores. Values are `hat`, `pca`. |
| `threshold_multiplier` | `double` | `2.0` | Multiplier on the mean leverage reference level. |
| `absolute_threshold` | `double` | `NaN` | Use a fixed leverage cutoff instead of scaling a calibration reference level. |
| `n_components` | `int` | `0` | Required positive count for PCA, including when columns equal or outnumber rows. Minimum `0`. |
| `center` | `bool` | `true` | Centre spectra on the calibration means before assessing leverage. |

A parameter that a call leaves unset (`None` in Python, `NULL` in R) takes the default of this table.

## API and bindings

**C ABI:** [`n4m_outlier_detection_high_leverage_apply`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/outlier_detection.h#L75) · [`n4m_outlier_detection_high_leverage_create`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/outlier_detection.h#L61) · [`n4m_outlier_detection_high_leverage_destroy`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/outlier_detection.h#L69) · [`n4m_outlier_detection_high_leverage_fit`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/outlier_detection.h#L71) · [`n4m_outlier_detection_high_leverage_is_fitted`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/outlier_detection.h#L73) · [`n4m_outlier_detection_high_leverage_threshold`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/outlier_detection.h#L79). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`HighLeverageFilter(*, method='hat', threshold_multiplier=2, absolute_threshold=None, n_components=0, center=True)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L3783).

```python
from n4m.roles import HighLeverageFilter

model = HighLeverageFilter()
model.fit(X_train)
keep = model.get_mask(X_train)
```

Use one sample per row. A true value keeps that training row.

**R (source-verified):** [`n4m_high_leverage(method = "hat", threshold_multiplier = 2.0, absolute_threshold = NULL, n_components = 0L, center = TRUE)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L1203).

```r
library(n4m)
spec <- n4m_high_leverage()
fit <- n4m_estimator_fit(spec, X_train)
keep <- n4m_sample_mask(fit, X_train)
```

Use training spectra only.

**MATLAB / Octave (source-verified):** [`n4m.RolePipeline(steps, featureNames, options)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/RolePipeline.m).

```matlab
addpath('bindings/matlab');
step = struct('method_id', 'filters.high_leverage');
model = n4m.RolePipeline({step});
model.fit(X_train, []);
keep = model.fitKeepMask();
model.close();
```

Use training spectra only.

**JavaScript / WASM (source-verified):** [`HighLeverageFilter.fit(X_train)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L3993).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const model = new n4m.HighLeverageFilter();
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
let id = "filters.high_leverage";
let inputs = FitInputs::new(x);
let mut model = Estimator::new(&ctx, id, None)?;
model.fit(&ctx, &inputs)?;
let keep = model.apply_mask(&ctx, x, None)?;
```

Represent matrices with n4m::MatrixRef. x contains one sample per row.

## Explanations

### Bibliographic source

Rousseeuw & van Zomeren (1990), *Unmasking Multivariate Outliers and Leverage Points*, JASA 85, 633–639, DOI 10.1080/01621459.1990.10474920 (https://doi.org/10.1080/01621459.1990.10474920), provides the leverage/outlier context; the fallback and thresholds here are implementation-specific.

### Mathematical principle

After optional centring, hat mode uses $h_i=x_i^T(X^TX+\lambda I)^{-1}x_i$ with $\lambda=10^{-10}\operatorname{tr}(X^TX)/p$ for $p$ columns. PCA mode measures leverage in the retained score space. Rows pass at or below twice the mean training leverage by default. Change `threshold_multiplier` or set `absolute_threshold` in (0, 1).

### Appropriate uses

Detecting calibration samples geometrically remote from the fitted X design space.

### Limits and validation

With at least as many columns as rows, even hat mode uses PCA. PCA requires a positive `n_components`. Choose a small count for spectra. Keeping all $n-1$ centred directions can make the leverages nearly equal.

### Implementation

Python role API `n4m.outlier_detection.HighLeverageFilter`; ABI 2 family `n4m_outlier_detection_high_leverage_{create,fit,apply,threshold,destroy}`.

The ABI-2 implementation is the `n4m_outlier_detection_high_leverage_*` lifecycle in libn4m.

### Sources and provenance

https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/filters/high_leverage.h; https://doi.org/10.1080/01621459.1990.10474920

## Qualification

The primary reference uses NumPy SVD leverage (composed stock primitives).

The centered column [-2,0,2] has leverages [0.5,0,0.5] and retained rank one. At cutoff 0.25 only the middle row passes.

Exact discrete results and the declared floating-point budget.
`bindings/python/tests/test_s17b_analytic_witnesses.py:test_hat_leverage_from_a_single_centered_column`


---

_See also_: [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)