# `pds` — Piecewise Direct Standardisation

_Group_: **Calibration transfer** · _Registry tolerance_: `1e-08`
 · _Parity reference_: **published reference** (chemotools.adaptation.PiecewiseDirectStandardization)

## Description

Transfer between instruments by regressing each target wavelength on a small source wavelength neighbourhood.

### Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `window_half_width` | `int` | `2` | Half-width (in channels) of the PDS local regression window. Minimum `0`. |
| `local_model` | `enum` | `"least_squares"` | Fit through-origin least squares or centered PLS with an intercept. Values are `least_squares`, `pls`. |
| `n_components` | `int` | `2` | Set the number of latent components for each local PLS fit. The fit is bounded by the local window width. Minimum `1`. |
| `scale` | `bool` | `true` | Optionally scale the predictors and target before the local PLS fit. |
| `blend` | `double` | `0.0` | Assign this fraction of the fitted map to an additional global PLS regression. Minimum `0.0`. Maximum `1.0`. |
| `preset` | `enum` | `"none"` | chemotools uses scaled local PLS. specproc uses unscaled local PLS and accepts a global blend. Values are `none`, `chemotools`, `specproc`. |

### Presets

`preset="<id>"` applies the values below. Fixed values are the package's conventions; an explicit other value is refused. Defaults are package argument defaults that an explicit value overrides. An explicit value equal to the catalog default counts as unset under a preset; use `preset="none"` to run with explicit options only.

| Preset | Reference | Fixed | Defaults |
|---|---|---|---|
| `chemotools` | chemotools PiecewiseDirectStandardization | `local_model=pls` | — |
| `specproc` | specProc PDS | `local_model=pls`, `scale=false` | — |

## Explanations

### Bibliographic source

Wang, Y., Veltkamp, D. J. & Kowalski, B. R. (1991). Multivariate instrument standardization. Analytical Chemistry 63(23), 2750–2756. https://doi.org/10.1021/ac00023a016

### Mathematical principle

For each target wavelength, fit a regression using a clipped source window on paired standards. The default uses a through-origin pseudoinverse. Local PLS can include a contribution from a global SIMPLS model.

For $p$ aligned wavelengths and half-width $w$, use source indices $J_j=[j-w,j+w]$ clipped to the measured range. The default fits $b_j=X_{:J_j}^+Y_{:j}$ and predicts $x_{J_j}b_j$. At $w=0$ this gives one gain per wavelength. At $w\ge p-1$ every window covers the spectrum and the result equals through-origin DS.

### Appropriate uses

Transfer between instruments by regressing each target wavelength on a small source wavelength neighbourhood.

PDS models local changes with fewer coefficients than DS. Choose the window on held-out paired standards. A linear map cannot correct a nonlinear detector response.

### Limits and validation

The local PLS rank is limited by the window width and the number of standards minus one. Validate the window and component count together.

### Implementation

The least-squares fit uses a pseudoinverse. Local PLS includes an intercept and can blend local and global predictions.

Comparisons use chemotools (commit c7a53094) with `preset="chemotools"` and R specProc 0.9.0 with `preset="specproc"`.

### Sources and provenance

Current implementation: [cpp/src/core/extra_pls.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/extra_pls.cpp).

## Qualification

Comparison with [chemotools.adaptation.PiecewiseDirectStandardization c7a53094c3b4ec789e3e4985c5bea95870426298](https://github.com/paucablop/chemotools/blob/c7a53094c3b4ec789e3e4985c5bea95870426298/chemotools/adaptation/_piecewise_direct_standardization.py) using `preset="chemotools"`.


### API and bindings

**C ABI:** [`n4m_domain_adaptation_pds_fit`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/domain_adaptation.h#L303). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`PDS(*, window_half_width=2, local_model='least_squares', n_components=2, scale=True, blend=0, preset='none')`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L5924).

```python
from n4m.roles import PDS

model = PDS()
model.fit(X_train, X_target=X_target)
transformed = model.transform(X_new)
```

Use one sample per row. Pair each row of X_target with the same sample in X_train. Keep the same columns for new samples in X_new.

**R (source-verified):** [`n4m_pds(window_half_width = 2L, local_model = "least_squares", n_components = 2L, scale = TRUE, blend = 0.0, preset = "none")`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L1563).

```r
library(n4m)
spec <- n4m_pds()
fit <- n4m_estimator_fit(spec, X_train, X_target = X_target)
transformed <- n4m_estimator_transform(fit, X_new)
```

Use training and new spectra with the same columns in the same order. Pair source and target calibration spectra in the same row order.

**MATLAB / Octave (source-verified):** [`n4m.RolePipeline(steps, featureNames, options)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/RolePipeline.m).

```matlab
addpath('bindings/matlab');
step = struct('method_id', 'models.transfer.pds');
model = n4m.RolePipeline({step});
model.fit(X_train, [], struct('X_target', X_target));
transformed = model.transform(X_new);
model.close();
```

Use training and new spectra with the same columns in the same order. Pair source and target calibration spectra in the same row order.

**JavaScript / WASM (source-verified):** [`PDS.fit(X_train, undefined, { XTarget: X_target })`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L6314).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const model = new n4m.PDS();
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
let id = "models.transfer.pds";
let inputs = FitInputs::new(x).x_target(x_target);
let mut model = Estimator::new(&ctx, id, None)?;
model.fit(&ctx, &inputs)?;
let transformed = model.transform(&ctx, x_new)?;
```

Represent matrices with n4m::MatrixRef. x contains one sample per row. Pair each row of x_target with the same sample in x. Keep the same column order for new samples in x_new.

### Benchmarks

_This source page has no benchmark results. Qualified documentation builds add the recorded scenarios here._

---

_See also_: [benchmark overview](../benchmarks/overview.md) · [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)