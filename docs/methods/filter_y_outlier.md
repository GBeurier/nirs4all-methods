# `filter_y_outlier` — Univariate target outlier filter

_Group_: **Sample / feature filters** · _C ABI_: `n4m_outlier_detection_y_outlier_*`

## Description

Univariate outlier filter on the target vector ``y``.

## Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `method` | `enum` | `"iqr"` | Select the statistic used to estimate acceptable bounds on the calibration response. Values are `iqr`, `zscore`, `percentile`, `mad`. |
| `threshold` | `double` | `0.0` | Multiplier for IQR fences or magnitude cutoff for the standardized deviation used by the selected rule. 0 takes the published value of the rule: 1.5 for iqr, 3 for zscore, and 3.5 for mad (Iglewicz and Hoaglin 1993, with the MAD multiplied by 1.4826). |
| `lower_percentile` | `double` | `1.0` | Lowest accepted response quantile for the percentile rule. Minimum `0.0`. Maximum `100.0`. |
| `upper_percentile` | `double` | `99.0` | Highest accepted response quantile for the percentile rule. Minimum `0.0`. Maximum `100.0`. |
| `diagnostics` | `bool` | `false` | Return lower and upper training bounds, center and scale for the selected rule. |
| `preset` | `enum` | `"none"` | The feature_engine_1_9 preset refuses a zero fitted span for the selected trimming method. Its threshold is 1.5 for every rule. Values are `none`, `feature_engine_1_9`. |

### Presets

`preset="<id>"` applies the values below. Fixed values are the package's conventions; an explicit other value is refused. Defaults are package argument defaults that an explicit value overrides. An explicit value equal to the catalog default counts as unset under a preset; use `preset="none"` to run with explicit options only.

| Preset | Reference | Fixed | Defaults |
|---|---|---|---|
| `feature_engine_1_9` | feature-engine 1.9.4 OutlierTrimmer rejects a zero fitted span | `constant_span=refuse` | `threshold=1.5` |

## API and bindings

**C ABI (ABI 2):** [`n4m_outlier_detection_y_outlier_apply`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/outlier_detection.h#L52) · [`n4m_outlier_detection_y_outlier_create`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/outlier_detection.h#L43) · [`n4m_outlier_detection_y_outlier_destroy`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/outlier_detection.h#L47) · [`n4m_outlier_detection_y_outlier_fit`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/outlier_detection.h#L49) · [`n4m_outlier_detection_y_outlier_is_fitted`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/outlier_detection.h#L56). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`YOutlierFilter(*, method='iqr', threshold=0, lower_percentile=1, upper_percentile=99, diagnostics=False, preset='none')`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L3871).

```python
from n4m.roles import YOutlierFilter

model = YOutlierFilter()
model.fit(X_train, y_train)
keep = model.get_mask(X_train, y_train)
```

Use one sample per row. Put the corresponding measured responses in y_train. A true value keeps that training row.

**R (source-verified):** [`n4m_y_outlier(method = "iqr", threshold = 0.0, lower_percentile = 1.0, upper_percentile = 99.0, diagnostics = FALSE, preset = "none")`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L1191).

```r
library(n4m)
spec <- n4m_y_outlier()
fit <- n4m_estimator_fit(spec, X_train, y = y_train)
keep <- n4m_sample_mask(fit, X_train, y = y_train)
```

Use training spectra only. Match the response to the sample rows.

**MATLAB / Octave (source-verified):** [`n4m.RolePipeline(steps, featureNames, options)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/RolePipeline.m).

```matlab
addpath('bindings/matlab');
step = struct('method_id', 'filters.y_outlier');
model = n4m.RolePipeline({step});
model.fit(X_train, y_train);
keep = model.fitKeepMask();
model.close();
```

Use training spectra only. Match the response to the sample rows.

**JavaScript / WASM (source-verified):** [`YOutlierFilter.fit(X_train, y_train)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L4110).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const model = new n4m.YOutlierFilter();
let keep;
try {
  model.fit(X_train, y_train);
  keep = model.getMask(X_train, y_train);
} finally {
  model.dispose();
}
```

Use matrices with rows, cols and a row-major Float64Array named data. Use one sample per row. Put the corresponding measured responses in y_train. A true value keeps that training row.

**Rust (source-verified):** [`n4m::roles::Estimator::new`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/rust/n4m/src/roles.rs).

```rust
use n4m::Context;
use n4m::roles::{Estimator, FitInputs};

let ctx = Context::new()?;
let id = "filters.y_outlier";
let inputs = FitInputs::new(x).y(y);
let mut model = Estimator::new(&ctx, id, None)?;
model.fit(&ctx, &inputs)?;
let keep = model.apply_mask(&ctx, x, Some(y))?;
```

Represent matrices with n4m::MatrixRef. x contains one sample per row. y holds the corresponding measured responses.

## Explanations

### Bibliographic source

No single paper defines this four-rule facade. IQR fences, z scores, percentiles, and scaled MAD are classical robust/descriptive rules; the exact NumPy-compatible percentile interpolation is source-defined. The limit 3.5 of the MAD rule: Iglewicz, B. & Hoaglin, D. C. (1993). *How to Detect and Handle Outliers*. ASQC Quality Press.

### Mathematical principle

Fit one interval on y: IQR uses $[Q_1-tIQR,Q_3+tIQR]$; z score uses $[\mu-t\sigma,\mu+t\sigma]$; percentile uses configured quantiles; MAD uses $[m-t(1.4826\,MAD),m+t(1.4826\,MAD)]$. Apply keeps values inside the learned bounds and returns mask plus counts. Quantiles use linear interpolation. By default t is 1.5 (IQR), 3 (z score) or 3.5 (MAD, Iglewicz and Hoaglin 1993).

### Appropriate uses

Auditable removal or flagging of extreme reference values before fitting a calibration model.

### Limits and validation

Filtering y narrows the calibration domain and can bias validation. Z score assumes a meaningful mean/scale; IQR and MAD can degenerate on tied values. Fit bounds only on the training partition.

### Implementation

Python role API `n4m.outlier_detection.YOutlierFilter`; ABI 2 family `n4m_outlier_detection_y_outlier_{create,fit,apply,is_fitted,destroy}`.

The ABI-2 implementation is the `n4m_outlier_detection_y_outlier_*` lifecycle in libn4m.

### Sources and provenance

https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/filters/y_outlier.h

## Qualification

Primary reference: feature_engine OutlierTrimmer 1.9.4.
Use one target column, both tails and an explicit native threshold (0, the default, takes 1.5 for iqr, 3 for zscore and 3.5 for mad). Map zscore to gaussian, use the same IQR fold, and multiply the native MAD threshold by 1.4826 × 0.67449. For percentile use symmetric percentiles with a lower tail at most 20%.

[Package source or manual](https://feature-engine.trainindata.com/en/latest/api_doc/outliers/OutlierTrimmer.html)

Exact retained-row mask for IQR, Gaussian, MAD and symmetric percentile trimming.

8 CLI fixtures passed (maximum absolute difference 0, maximum relative difference 0 for nonzero reference terms). Elementwise budget 1e-12 + 1e-10 × |reference|.
`benchmarks/cross_binding/tests/test_published_diagnostics.py:test_published_diagnostic`


---

_See also_: [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)