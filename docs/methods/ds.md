# `ds` — Direct Standardisation

_Group_: **Calibration transfer** · _Registry tolerance_: `1e-08`
 · _Parity reference_: **published reference** (chemotools.adaptation.DirectStandardization)

## Description

Transfer spectra from one instrument to another with a paired, affine wavelength map.

### Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `fit_intercept` | `bool` | `false` | Center both blocks and restore the target mean after mapping. |
| `n_components` | `int` | `0` | Cap retained singular directions. Zero retains all resolved directions. Minimum `0`. |
| `tol` | `double` | `0.0` | Relative cutoff. Zero uses machine epsilon times the larger source dimension. Minimum `0.0`. |
| `preset` | `enum` | `"none"` | specproc centers both blocks and truncates singular values at a relative tolerance of 1e-8. Values are `none`, `specproc`. |

### Presets

`preset="<id>"` applies the values below. Fixed values are the package's conventions; an explicit other value is refused. Defaults are package argument defaults that an explicit value overrides. An explicit value equal to the catalog default counts as unset under a preset; use `preset="none"` to run with explicit options only.

| Preset | Reference | Fixed | Defaults |
|---|---|---|---|
| `specproc` | specProc DS, centered truncated SVD | `fit_intercept=true` | `tol=1e-8` |

## Explanations

### Bibliographic source

Wang, Y., Veltkamp, D. J. & Kowalski, B. R. (1991). Multivariate instrument standardization. Analytical Chemistry 63(23), 2750–2756. https://doi.org/10.1021/ac00023a016

### Mathematical principle

Fit a map from paired secondary spectra to the primary grid by singular value decomposition. The default `fit_intercept=False` cannot model a constant offset. With an intercept, centre both blocks and restore the primary mean after mapping.

For paired standards $X,Y$, fit $B=X^+Y$ and predict $xB$. With an intercept, compute $B$ from centered standards and predict $(x-\bar x)B+\bar y$.

### Appropriate uses

Transfer spectra from one instrument to another with a paired, affine wavelength map.

DS can represent wavelength-dependent linear changes. It estimates one coefficient per source channel for each target wavelength. With fewer standards than channels, the minimum-norm solution can transfer poorly outside the calibration range. PDS needs fewer coefficients for local changes.

### Limits and validation

Check transfer on independent paired spectra. With an intercept, the source standards must have resolved variation.

### Implementation

The default uses the minimum-norm solution. The specProc 0.9.0 preset centres both blocks and uses a relative singular-value cutoff of 1e-8.

For comparison with chemotools `DirectStandardization` (revision c7a53094), use an uncentred minimum-norm fit and the NumPy SVD rank cutoff.

### Sources and provenance

Current implementation: [cpp/src/core/extra_pls.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/extra_pls.cpp).

## Qualification

Comparison with [chemotools.adaptation.DirectStandardization c7a53094c3b4ec789e3e4985c5bea95870426298](https://github.com/paucablop/chemotools/blob/c7a53094c3b4ec789e3e4985c5bea95870426298/chemotools/adaptation/_direct_standardization.py).


### API and bindings

**C ABI:** [`n4m_domain_adaptation_ds_fit`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/domain_adaptation.h#L318). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`DS(*, fit_intercept=False, n_components=0, tol=0, preset='none')`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L5890).

```python
from n4m.roles import DS

model = DS()
model.fit(X_train, X_target=X_target)
transformed = model.transform(X_new)
```

Use one sample per row. Pair each row of X_target with the same sample in X_train. Keep the same columns for new samples in X_new.

**R (source-verified):** [`n4m_ds(fit_intercept = FALSE, n_components = 0L, tol = 0.0, preset = "none")`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L1557).

```r
library(n4m)
spec <- n4m_ds()
fit <- n4m_estimator_fit(spec, X_train, X_target = X_target)
transformed <- n4m_estimator_transform(fit, X_new)
```

Use training and new spectra with the same columns in the same order. Pair source and target calibration spectra in the same row order.

**MATLAB / Octave (source-verified):** [`n4m.RolePipeline(steps, featureNames, options)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/RolePipeline.m).

```matlab
addpath('bindings/matlab');
step = struct('method_id', 'models.transfer.ds');
model = n4m.RolePipeline({step});
model.fit(X_train, [], struct('X_target', X_target));
transformed = model.transform(X_new);
model.close();
```

Use training and new spectra with the same columns in the same order. Pair source and target calibration spectra in the same row order.

**JavaScript / WASM (source-verified):** [`DS.fit(X_train, undefined, { XTarget: X_target })`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L6277).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const model = new n4m.DS();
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
let id = "models.transfer.ds";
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