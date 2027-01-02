# `pp_piecewise_direct_standardization` — Piecewise direct standardization (PDS)

_Group_: **Signal transforms** · _C ABI_: `n4m_domain_adaptation_piecewise_direct_standardization_*`

## Description

Transfer paired spectra between instruments using local wavelength regressions.

## Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `window_size` | `int` | `5` | Sets the local source half-width to the integer part of half the setting, with both endpoints included. Minimum `1`. |
| `fit_intercept` | `bool` | `true` | Fit an additive shift between the paired source and target spectra. |
| `ridge` | `double` | `0.0` | Squared-coefficient penalty on slopes only. A fitted intercept is unpenalized. Minimum `0.0`. |

## API and bindings

**C ABI:** [`n4m_domain_adaptation_piecewise_direct_standardization_create`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/domain_adaptation.h#L251) · [`n4m_domain_adaptation_piecewise_direct_standardization_destroy`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/domain_adaptation.h#L254) · [`n4m_domain_adaptation_piecewise_direct_standardization_fit`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/domain_adaptation.h#L256) · [`n4m_domain_adaptation_piecewise_direct_standardization_is_fitted`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/domain_adaptation.h#L262) · [`n4m_domain_adaptation_piecewise_direct_standardization_transform`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/domain_adaptation.h#L259). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`PiecewiseDirectStandardization(*, window_size=5, fit_intercept=True, ridge=0)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L7862).

```python
from n4m.roles import PiecewiseDirectStandardization

model = PiecewiseDirectStandardization()
model.fit(X_train, X_target=X_target)
transformed = model.transform(X_new)
```

Use one sample per row. Pair each row of X_target with the same sample in X_train. Keep the same columns for new samples in X_new.

**R (source-verified):** [`n4m_piecewise_direct_standardization(window_size = 5L, fit_intercept = TRUE, ridge = 0.0)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L1965).

```r
library(n4m)
spec <- n4m_piecewise_direct_standardization()
fit <- n4m_estimator_fit(spec, X_train, X_target = X_target)
transformed <- n4m_estimator_transform(fit, X_new)
```

Use training and new spectra with the same columns in the same order. Pair source and target calibration spectra in the same row order.

**MATLAB / Octave (source-verified):** [`n4m.RolePipeline(steps, featureNames, options)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/RolePipeline.m).

```matlab
addpath('bindings/matlab');
step = struct('method_id', 'preprocessing.transfer.piecewise_direct_standardization');
model = n4m.RolePipeline({step});
model.fit(X_train, [], struct('X_target', X_target));
transformed = model.transform(X_new);
model.close();
```

Use training and new spectra with the same columns in the same order. Pair source and target calibration spectra in the same row order.

**JavaScript / WASM (source-verified):** [`PiecewiseDirectStandardization.fit(X_train, undefined, { XTarget: X_target })`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L8475).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const model = new n4m.PiecewiseDirectStandardization();
let transformed;
try {
  model.fit(X_train, undefined, { XTarget: X_target });
  transformed = model.transform(X_new);
} finally {
  model.dispose();
}
```

Use matrices with rows, cols and a row-major Float64Array named data. Use one sample per row. Pair each row of X_target with the same sample in X_train. Keep the same columns for new samples in X_new.

**Rust (source-verified):** [`n4m::roles::Estimator::new`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/rust/n4m/src/roles.rs).

```rust
use n4m::Context;
use n4m::roles::{Estimator, FitInputs};

let ctx = Context::new()?;
let id = "preprocessing.transfer.piecewise_direct_standardization";
let inputs = FitInputs::new(x).x_target(x_target);
let mut model = Estimator::new(&ctx, id, None)?;
model.fit(&ctx, &inputs)?;
let transformed = model.transform(&ctx, x_new)?;
```

Represent matrices with n4m::MatrixRef. x contains one sample per row. Pair each row of x_target with the same sample in x. Keep the same column order for new samples in x_new.

## Explanations

### Bibliographic source

Wang, Veltkamp & Kowalski (1991). *Multivariate instrument standardization*. [DOI](https://doi.org/10.1021/ac00023a016).

Wang & Kowalski (1992). *Calibration Transfer and Measurement Stability of Near-Infrared Spectrometers*. [DOI](https://doi.org/10.1366/0003702924124808).

Bouveresse & Massart (1996) discuss improvements to the existing procedure, including the choice of transfer samples. [DOI](https://doi.org/10.1016/0169-7439(95)00074-7).

### Mathematical principle

For target channel $j$, the paired target values are regressed by least squares, with an intercept (`fit_intercept`) and optional `ridge`, on the source channels of the window $[j-h,\,j+h]$ with $h=\lfloor \mathrm{window\_size}/2\rfloor$, clipped at the spectrum ends. The local coefficients form a banded transfer map applied to new source spectra.

### Appropriate uses

Instrument transfer when wavelength-local response differences make one dense global DS map unnecessarily flexible.

### Limits and validation

Use paired standards with aligned channels. Edge windows are shorter. A setting of even width spans one extra channel in the interior. With zero ridge, a rank-deficient window uses the minimum-norm fit.

### Implementation

Each regression uses the supplied standards and a fixed window radius. The ridge penalty applies to the local slopes only. There is no automatic sample selection or local rank search.

### Sources and provenance

https://doi.org/10.1021/ac00023a016; https://doi.org/10.1366/0003702924124808; https://doi.org/10.1016/0169-7439(95)00074-7; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/c_api/c_api_advanced.cpp

## Qualification

Comparison with [specProc::pds + predict 0.9.0](https://cran.r-project.org/web/packages/specProc/refman/specProc.html).

The comparison used paired standards, an odd window width, an intercept, full local rank and zero ridge. At radius three the largest reported difference between specProc 0.9.0 and high-precision least squares was 1.97e-10. This figure has not been independently verified.


---

_See also_: [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)