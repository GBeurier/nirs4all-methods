# `pp_piecewise_direct_standardization` — Piecewise direct standardization (PDS)

_Group_: **Signal transforms** · _C ABI_: `n4m_domain_adaptation_piecewise_direct_standardization_*`

## Description

PDS: local regressions mapping source windows to target wavelengths.

## Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `window_size` | `int` | `5` | Sets the local source half-width to the integer part of half the setting, with both endpoints included. Minimum `1`. |
| `fit_intercept` | `bool` | `true` | Fit an additive shift between the paired source and target spectra. |
| `ridge` | `double` | `0.0` | Nonnegative squared-coefficient penalty stabilizing the transfer regression. Minimum `0.0`. |

## API and bindings

**C ABI (ABI 2):** [`n4m_domain_adaptation_piecewise_direct_standardization_create`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/domain_adaptation.h#L153) · [`n4m_domain_adaptation_piecewise_direct_standardization_destroy`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/domain_adaptation.h#L156) · [`n4m_domain_adaptation_piecewise_direct_standardization_fit`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/domain_adaptation.h#L158) · [`n4m_domain_adaptation_piecewise_direct_standardization_is_fitted`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/domain_adaptation.h#L164) · [`n4m_domain_adaptation_piecewise_direct_standardization_transform`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/domain_adaptation.h#L161). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`PiecewiseDirectStandardization(*, window_size=5, fit_intercept=True, ridge=0)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L7118).

```python
from n4m.roles import PiecewiseDirectStandardization

model = PiecewiseDirectStandardization()
model.fit(X_train, X_target=X_target)
transformed = model.transform(X_new)
```

Use one sample per row. Pair each row of X_target with the same sample in X_train. Keep the same columns for new samples in X_new.

**R (source-verified):** [`n4m_piecewise_direct_standardization(window_size = 5L, fit_intercept = TRUE, ridge = 0.0)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L1843).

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

**JavaScript / WASM (source-verified):** [`PiecewiseDirectStandardization.fit(X_train, undefined, { XTarget: X_target })`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L7805).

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

Bouveresse & Massart (1996), *Improvement of the piecewise direct standardisation procedure for the transfer of NIR spectra for multivariate calibration*, Chemometrics and Intelligent Laboratory Systems 32(2), 201–213, https://doi.org/10.1016/0169-7439(95)00074-7. The direct standardization it extends is Wang, Veltkamp & Kowalski (1991), *Multivariate instrument standardization*, Analytical Chemistry 63(23), 2750–2756, https://doi.org/10.1021/ac00023a016; the piecewise variant applied to NIR spectrometers is described in Wang & Kowalski (1992), *Calibration Transfer and Measurement Stability of Near-Infrared Spectrometers*, Applied Spectroscopy 46(5), 764–771, https://doi.org/10.1366/0003702924124808.

### Mathematical principle

For target channel $j$, the paired target values are regressed by least squares, with an intercept (`fit_intercept`) and optional `ridge`, on the source channels of the window $[j-h,\,j+h]$ with $h=\lfloor \mathrm{window\_size}/2\rfloor$, clipped at the spectrum ends. The local coefficients form a banded transfer map applied to new source spectra.

### Appropriate uses

Instrument transfer when wavelength-local response differences make one dense global DS map unnecessarily flexible.

### Limits and validation

Requires aligned paired standards. Window width trades locality against conditioning; edge windows differ in size and local linear maps cannot correct nonlinear detector effects. With too few pairs for a window, or a window of lower rank, the regression has the minimum norm, as in direct standardization. An even `window_size` spans `window_size + 1` channels. The agreement with the published implementation below holds for odd `window_size` and windows of at most n_pairs − 1 channels.

### Implementation

`n4m.domain_adaptation.standardization.PiecewiseDirectStandardization` uses `n4m_domain_adaptation_piecewise_direct_standardization_*`; window regressions are implemented in `cpp/src/c_api/c_api_advanced.cpp`.

The ABI-2 implementation is the `n4m_domain_adaptation_piecewise_direct_standardization_*` lifecycle in libn4m.

### Sources and provenance

https://doi.org/10.1016/0169-7439(95)00074-7; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/c_api/c_api_advanced.cpp

## Qualification

Primary reference: specProc::pds + predict 0.9.0.
Paired standards, odd window_size, no ridge, fit_intercept=True, full local rank. specProc win=(window_size−1)/2, ncomp=window_size, alpha=0.

[Package source or manual](https://cran.r-project.org/web/packages/specProc/refman/specProc.html)

R 4.3.3, direct package fit and S3 predict on held-out source rows.

32 transfer pairs and five held-out source rows, with exact and noisy targets.
Complete held-out array.

Elementwise atol 1e-12 + rtol 1e-10. At radius three, local QR at 50 and 80 digits and the MF6 conditioning test check both arms. On the two held-out fixtures, n4m differs from QR by at most 4.0e-15. The stock SIMPLS error reaches 1.97e-10 and depends on BLAS.
`benchmarks/cross_binding/tests/test_s20b_published.py:test_transfer`


---

_See also_: [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)