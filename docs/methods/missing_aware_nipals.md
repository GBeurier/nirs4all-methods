# `missing_aware_nipals` — Missing-aware NIPALS

_Group_: **Missing data** · _Registry tolerance_: `1e-08`
 · _Parity reference_: **published reference, recorded draws** (mixOmics::pls(mode='regression', scale=FALSE))

## Description

Missing-aware NIPALS PLS (§13)

> **Registry note** — NIPALS that skips missing X cells (mixOmics pls, regression mode, unscaled); rows with a missing response are not used as targets. On complete inputs it is centred, unscaled PLS, so R pls::plsr is the reference here; the missing-value scenarios use mixOmics::pls 6.26.0.

### Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `n_components` | `int` | `2` | Number of latent components extracted (k). Minimum `1`. |
| `tol` | `double` | `1e-26` | Must be strictly positive. Stop when both squared changes in the normalized X and Y directions fall below it. Minimum `0.0`. |
| `max_iter` | `int` | `10000` | Per-component sweep budget. Minimum `1`. |
| `on_exhaustion` | `enum` | `"error"` | Use error to fail on exhaustion, or keep_last to retain the last iterate after max_iter sweeps. Values are `error`, `keep_last`. |
| `missing_response` | `enum` | `"drop_rows"` | Use drop_rows for complete response rows or observed_entries for cellwise response updates. Values are `drop_rows`, `observed_entries`. |
| `preset` | `enum` | `"none"` | mixomics keeps the last iterate with tolerance 1e-6 and a budget of 101 sweeps. Values are `none`, `mixomics`. |

### Presets

`preset="<id>"` applies the values below. Fixed values are the package's conventions; an explicit other value is refused. Defaults are package argument defaults that an explicit value overrides. An explicit value equal to the catalog default counts as unset under a preset; use `preset="none"` to run with explicit options only.

| Preset | Reference | Fixed | Defaults |
|---|---|---|---|
| `mixomics` | mixOmics pls NIPALS. Use max_iter = max.iter + 1 and missing_response=observed_entries for missing Y cells. | `on_exhaustion=keep_last` | `tol=1e-6`, `max_iter=101` |

## Explanations

### Bibliographic source

Rohart, F., Gautier, B., Singh, A. and Lê Cao, K.-A. (2017). mixOmics: An R package for
'omics feature selection and multiple data integration. PLOS Computational Biology 13(11),
e1005752. [DOI](https://doi.org/10.1371/journal.pcbi.1005752).

### Mathematical principle

Regression NIPALS uses observed predictor values for calibration means, iterative updates and
deflation. The default `drop_rows` policy drops rows with any missing response. The
`observed_entries` profile estimates each response mean, score and loading from the
available cells and uses zero for centred missing response entries in coefficient
reconstruction. Prediction replaces missing predictors with their calibration means.

With $O_i$ the observed channels of spectrum $i$, and loading weight $w_j$, the training score is $t_i=\sum_{j\in O_i}x_{ij}w_j/\sum_{j\in O_i}w_j^2$ for the current centred residual matrix when the denominator is positive. If no observed channel has nonzero weight, set $t_i=0$. For prediction, use calibration means for missing query predictors.

### Appropriate uses

Fit a latent calibration when some wavelength intensities are missing.

Use when predictor spectra contain scattered missing entries. With the default complete-response policy, at least two complete response
rows must remain. Choose the observed-entry policy to fit with partially or entirely missing
response rows when each response column has observations.

### Limits and validation

Sixteen stock held-out cases passed to 6.67e-15 absolute and 1.97e-13 relative. The
forced-exhaustion fixture passed to 4.45e-15 absolute. Fixtures with partially and entirely
missing response rows passed to 2.67e-15 absolute. All 16 tightened-control cells passed in
the matched replay. See the <a href="../divergence-register.html#models.specialized.missing_aware_nipals">mixOmics divergences</a>.

### Implementation

The generic MissingAwareNIPALS regressor exposes the observed-response and exhaustion
controls. Prediction uses the fitted coefficients and training means. [Native
implementation](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/extra_pls.cpp).

The primary is R `mixOmics::pls(mode='regression', scale=FALSE)` 6.26.0. Use `tol=1e-6`,
`max_iter=101` and `on_exhaustion=keep_last` for stock stopping. Set
`missing_response=observed_entries` to match its cellwise missing-Y handling. The tighter
replay uses `tol=1e-26` and `max_iter=10000` and can still require the mixOmics exhaustion
policy. Match the component count for both replays.

### Sources and provenance

Current implementation: [cpp/src/core/extra_pls.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/extra_pls.cpp).


### API and bindings

**C ABI (ABI 2):** [`n4m_estimators_missing_aware_nipals_fit`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/estimators/regression.h#L376). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`MissingAwareNIPALS(*, n_components=2, tol=1e-26, max_iter=10000, on_exhaustion='error', missing_response='drop_rows', preset='none')`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L5237).

```python
from n4m.roles import MissingAwareNIPALS

model = MissingAwareNIPALS()
model.fit(X_train, y_train)
predictions = model.predict(X_new)
```

Use one sample per row. Put the corresponding measured responses in y_train. Keep the same columns for new samples in X_new.

**R (source-verified):** [`n4m_missing_aware_nipals(n_components = 2L, tol = 1e-26, max_iter = 10000L, on_exhaustion = "error", missing_response = "drop_rows", preset = "none")`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L1443).

```r
library(n4m)
spec <- n4m_missing_aware_nipals()
fit <- n4m_estimator_fit(spec, X_train, y = y_train)
predictions <- predict(fit, X_new)
```

Use training and new spectra with the same columns in the same order. Match the response to the sample rows.

**MATLAB / Octave (source-verified):** [`n4m.RolePipeline(steps, featureNames, options)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/RolePipeline.m).

```matlab
addpath('bindings/matlab');
step = struct('method_id', 'models.specialized.missing_aware_nipals');
model = n4m.RolePipeline({step});
model.fit(X_train, y_train);
predictions = model.predict(X_new);
model.close();
```

Use training and new spectra with the same columns in the same order. Match the response to the sample rows.

**JavaScript / WASM (source-verified):** [`MissingAwareNIPALS.fit(X_train, y_train)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L5706).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const model = new n4m.MissingAwareNIPALS();
let predictions;
try {
  model.fit(X_train, y_train);
  predictions = model.predict(X_new);
} finally {
  model.dispose();
}
```

Use matrices with rows, cols and a row-major Float64Array named data. Use one sample per row. Put the corresponding measured responses in y_train. Keep the same columns for new samples in X_new.

**Rust (source-verified):** [`n4m::roles::Estimator::new`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/rust/n4m/src/roles.rs).

```rust
use n4m::Context;
use n4m::roles::{Estimator, FitInputs};

let ctx = Context::new()?;
let id = "models.specialized.missing_aware_nipals";
let inputs = FitInputs::new(x).y(y);
let mut model = Estimator::new(&ctx, id, None)?;
model.fit(&ctx, &inputs)?;
let predictions = model.predict(&ctx, x_new)?;
```

Represent matrices with n4m::MatrixRef. x contains one sample per row. y holds the corresponding measured responses. Keep the same column order for new samples in x_new.

**Registry parity references** 📐

:::{card}
:class-card: external-refs

- 📐 **Primary** — mixOmics::pls(mode='regression', scale=FALSE) (R, established-package): Use preset=mixomics for stock stopping. Tight replay used mixOmics 6.26.0 with tol=1e-26, max.iter=10000 and stock predict. Sixteen cases passed with one to three responses and components; native and package both reached the convergence cap on the second component of one stress design.. The native and published calls use the same calibration matrix.

- 📐 **`ref.r_pls`** (R · r) — `pls` 2.8.5 · strict (rmse_rel ≤ 1e-08) — NIPALS that skips missing X cells (mixOmics pls, regression mode, unscaled); rows with a missing response are not used as targets. On complete inputs it is centred, unscaled PLS, so R pls::plsr is the reference here; the missing-value scenarios use mixOmics::pls 6.26.0.

:::

### Benchmarks

_This source page has no benchmark results. Qualified documentation builds add the recorded scenarios here._

---

_See also_: [benchmark overview](../benchmarks/overview.md) · [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)