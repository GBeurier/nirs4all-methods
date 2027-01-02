# `splice_correction` — n4m.transform.signal_conversion.splice_correction

_Namespace_: **`n4m.transform.signal_conversion`** · _Fully-qualified_: `n4m.transform.signal_conversion.splice_correction` · _Catalog id_: `preprocessing.signal_conversion.splice_correction`

## API surface

**C ABI:** no standalone exported symbol is declared for this method.

**Python (source-verified):** [`SpliceCorrection(*, splices=None, reference_segment=1, method='multiplicative', window=0, taper=False, axis_unit=None)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L7392).

```python
from n4m.roles import SpliceCorrection

model = SpliceCorrection(splices=splices)
model.fit(X_train, axis=axis)
transformed = model.transform(X_new)
```

Use one sample per row. Give the detector join positions in the units of the axis. List wavelengths in column order. Keep the same columns for new samples in X_new.

**R (source-verified):** [`n4m_splice_correction(splices = NULL, reference_segment = 1L, method = "multiplicative", window = 0.0, taper = FALSE, axis_unit = NULL)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L1889).

```r
library(n4m)
spec <- n4m_splice_correction(splices = splices)
fit <- n4m_estimator_fit(spec, X_train, axis = wavelengths)
transformed <- n4m_estimator_transform(fit, X_new)
```

Use training and new spectra with the same columns in the same order. Supply increasing wavelengths in nm. Set splices to the detector boundaries in wavelength units.

**MATLAB / Octave (source-verified):** [`n4m.RolePipeline(steps, featureNames, options)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/RolePipeline.m).

```matlab
addpath('bindings/matlab');
step = struct('method_id', 'preprocessing.signal_conversion.splice_correction');
step.params = struct('splices', splices);
model = n4m.RolePipeline({step});
model.fit(X_train, [], struct('axis', wavelengths));
transformed = model.transform(X_new);
model.close();
```

Use training and new spectra with the same columns in the same order. Supply increasing wavelengths in nm. Set splices to the detector boundaries in wavelength units.

**JavaScript / WASM (source-verified):** [`SpliceCorrection.fit(X_train, undefined, { axis })`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L8061).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const model = new n4m.SpliceCorrection({ splices });
let transformed;
try {
  model.fit(X_train, undefined, { axis });
  transformed = model.transform(X_new);
} finally {
  model.dispose();
}
```

Use matrices with rows, cols and a row-major Float64Array named data. Use one sample per row. Give the detector join positions in the units of the axis. List wavelengths in column order. Keep the same columns for new samples in X_new.

**Rust (source-verified):** [`n4m::roles::Estimator::new`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/rust/n4m/src/roles.rs).

```rust
use n4m::Context;
use n4m::roles::{Estimator, FitInputs, Params};

let ctx = Context::new()?;
let id = "preprocessing.signal_conversion.splice_correction";
let inputs = FitInputs::new(x).axis(&wavelengths);
let mut params = Params::new(&ctx, id)?;
params.set_double_array("splices", &splices)?;
let mut model = Estimator::new(&ctx, id, Some(&params))?;
model.fit(&ctx, &inputs)?;
let transformed = model.transform(&ctx, x_new)?;
```

Represent matrices with n4m::MatrixRef. Supply the detector join positions in splices, in the same units as the axis. Give wavelengths in nm in column order. Keep the same column order for new samples in x_new.

### Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `splices` | `double_array` (required) | `—` | Axis positions where successive detectors start. Give wavelengths or wavenumbers in the axis unit, rather than channel indices. |
| `reference_segment` | `int` | `1` | Zero-based index of the detector segment that stays unchanged. Minimum `0`. |
| `method` | `enum` | `"multiplicative"` | Use an additive offset or a multiplicative factor to correct segment mismatches. Values are `multiplicative`, `additive`. |
| `window` | `double` | `0.0` | Averaging width on each side in axis units. Zero uses the two adjacent bands. Minimum `0.0`. |
| `taper` | `bool` | `false` | If true, decrease the correction linearly along the axis from full strength at the splice to zero at the far end. Otherwise correct the entire segment uniformly. |
| `axis_unit` | `enum` (optional) | `"unspecified"` | Units used to interpret the spectral axis across each detector splice. Values are `unspecified`, `nm`, `um`, `cm-1`. |

A parameter that a call leaves unset (`None` in Python, `NULL` in R) takes the default of this table.

## Explanations

### Bibliographic source

Hueni & Bialek (2017), *Cause, effect, and correction of field spectroradiometer interchannel radiometric steps*, IEEE Journal of Selected Topics in Applied Earth Observations and Remote Sensing 10(4), 1542–1551, https://doi.org/10.1109/JSTARS.2016.2625043.

### Mathematical principle

Split the spectrum at the first band at or above each splice position. Work outwards from the reference detector. Match each segment to its corrected neighbour using the ratio or difference of the mean levels on either side of the splice.

### Appropriate uses

Removing interchannel steps of multi-detector field spectroradiometers (ASD, Spectral Evolution, SVC) after reflectance is computed from raw spectra.

### Limits and validation

The axis must increase strictly. Reverse both the axis and the spectra first if wavenumbers decrease. Every segment needs a band. A nonfinite correction gives NaN for that segment and all segments beyond it on the same side.

### Implementation

If a window contains no band on one side, use the nearest band on that side. A one-band segment receives the full correction even with tapering.

### Sources and provenance

https://doi.org/10.1109/JSTARS.2016.2625043; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/preprocessing/signal_conversion/splice_correction.cpp; https://github.com/GBeurier/nirs4all-methods/blob/main/parity/spectral_conversions/generate.py


_See also_: [methods index](index.md).