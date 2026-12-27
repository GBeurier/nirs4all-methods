# `reflectance_from_references` — n4m.transform.signal_conversion.reflectance_from_references

_Namespace_: **`n4m.transform.signal_conversion`** · _Fully-qualified_: `n4m.transform.signal_conversion.reflectance_from_references` · _Catalog id_: `preprocessing.signal_conversion.reflectance_from_references`

## API surface

**C ABI:** no standalone exported symbol is declared for this method.

**Python (source-verified):** [`ReflectanceFromReferences(*, white_reference=None, dark_reference=(), as_percent=False, clip='none', preset='none')`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L7169).

```python
from n4m.roles import ReflectanceFromReferences

model = ReflectanceFromReferences(white_reference=white_reference)
model.fit(X_train)
transformed = model.transform(X_new)
```

Use one sample per row. Supply a white reference value for each channel. Keep the same columns for new samples in X_new.

**R (source-verified):** [`n4m_reflectance_from_references(white_reference = NULL, dark_reference = c(), as_percent = FALSE, clip = "none", preset = "none")`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L1847).

```r
library(n4m)
spec <- n4m_reflectance_from_references(white_reference = white_reference)
fit <- n4m_estimator_fit(spec, X_train)
transformed <- n4m_estimator_transform(fit, X_new)
```

Use training and new spectra with the same columns in the same order. Supply a white reference value for each channel.

**MATLAB / Octave (source-verified):** [`n4m.RolePipeline(steps, featureNames, options)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/RolePipeline.m).

```matlab
addpath('bindings/matlab');
step = struct('method_id', 'preprocessing.signal_conversion.reflectance_from_references');
step.params = struct('white_reference', white_reference);
model = n4m.RolePipeline({step});
model.fit(X_train, []);
transformed = model.transform(X_new);
model.close();
```

Use training and new spectra with the same columns in the same order. Supply a white reference value for each channel.

**JavaScript / WASM (source-verified):** [`ReflectanceFromReferences.fit(X_train)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L7848).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const model = new n4m.ReflectanceFromReferences({ white_reference });
let transformed;
try {
  model.fit(X_train);
  transformed = model.transform(X_new);
} finally {
  model.dispose();
}
```

Use matrices with rows, cols and a row-major Float64Array named data. Use one sample per row. Supply a white reference value for each channel. Keep the same columns for new samples in X_new.

**Rust (source-verified):** [`n4m::roles::Estimator::new`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/rust/n4m/src/roles.rs).

```rust
use n4m::Context;
use n4m::roles::{Estimator, FitInputs, Params};

let ctx = Context::new()?;
let id = "preprocessing.signal_conversion.reflectance_from_references";
let inputs = FitInputs::new(x);
let mut params = Params::new(&ctx, id)?;
params.set_double_array("white_reference", &white_reference)?;
let mut model = Estimator::new(&ctx, id, Some(&params))?;
model.fit(&ctx, &inputs)?;
let transformed = model.transform(&ctx, x_new)?;
```

Represent matrices with n4m::MatrixRef. x holds raw readings. Supply one white reference per channel. Keep the same column order for new samples in x_new.

### Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `white_reference` | `double_array` (required) | `—` | Detector signal for the white standard at the measured wavelengths. |
| `dark_reference` | `double_array` | `[]` | Detector signal at the measured wavelengths in the absence of incident light. |
| `as_percent` | `bool` | `false` | Return reflectance on a 0 to 100 scale instead of as a fraction. |
| `clip` | `enum` | `"none"` | `none` (default) returns the unclipped ratio of Milton et al. (2009); `unit_interval` clips the fractional result to [0, 1] before the unit conversion, as PlantCV 4.7 `calibrate` does. Values are `none`, `unit_interval`. |
| `preset` | `enum` | `"none"` | `preset="plantcv"` sets clip=unit_interval (PlantCV 4.7). Values are `none`, `plantcv`. |

### Presets

`preset="<id>"` applies the values below. Fixed values are the package's conventions; an explicit other value is refused. Defaults are package argument defaults that an explicit value overrides. An explicit value equal to the catalog default counts as unset under a preset; use `preset="none"` to run with explicit options only.

| Preset | Reference | Fixed | Defaults |
|---|---|---|---|
| `plantcv` | PlantCV 4.7 reflectance (clipped to [0, 1]; one line per reference averaged upstream) | `clip=unit_interval` | — |

## Explanations

### Bibliographic source

Milton, Schaepman, Anderson, Kneubühler & Fox (2009), *Progress in field spectroscopy*, Remote Sensing of Environment 113, S92–S109, https://doi.org/10.1016/j.rse.2007.08.001.

### Mathematical principle

Per band, $R=s\,(X-D)/(W-D)$ with $X$ the sample signal, $W$ the white (or reference-panel radiance) spectrum, $D$ the optional dark spectrum and $s=100$ when `as_percent`. The same ratio gives transmittance against a blank reference. White and dark are parameters of the input width.

### Appropriate uses

Computing reflectance or transmittance from raw spectrometer counts when the file stores the sample, white and dark spectra (AvaSoft, OceanView, ASD, Spectral Evolution, SVC), for example before log(1/R) or Kubelka–Munk.

### Limits and validation

The counts must share integration time, averaging and gain, or be normalized (radiance, normalized DN); the method does not rescale them. Bands whose $W-D$ is not a finite positive number give NaN; bands with a reference at noise level give meaningless ratios. No panel calibration, nonlinearity, stray-light or detector splice correction is applied (see SpliceCorrection).

### Implementation

The native `preprocessing.signal_conversion.reflectance_from_references` transformer is exposed as ReflectanceFromReferences in Python and JS and as n4m_reflectance_from_references in R. The qualification tools can compare matched sample, white and dark inputs with independent R readers and vendor output.

### Sources and provenance

https://doi.org/10.1016/j.rse.2007.08.001; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/preprocessing/signal_conversion/reference_conversions.cpp; https://github.com/GBeurier/nirs4all-methods/blob/main/parity/spectral_conversions/vendor_check.py

## Qualification

Primary reference: plantcv.hyperspectral.calibrate 4.7.
Finite spectra and finite positive white-minus-dark spans. One across-track sample per scan line and one line per supplied reference. Both output units and out-of-range clipping are tested.

[Package source or manual](https://docs.plantcv.org/en/v4.7/calibrate/)

preset=plantcv; use the unmodified calibrate function with line × sample × band data. The package averages reference lines and clips to [0,1]. Percent output is a unit conversion. Altair 5.5.0. 9/9 portable CLI cells passed exactly (maximum absolute and relative differences 0).

Finite spectra and finite positive white-minus-dark spans. One across-track sample per scan line and one line per supplied reference. Both output units and out-of-range clipping are tested.
Complete calibrated spectra including clipping on both ends.

9/9 portable CLI cells passed exactly (maximum absolute and relative differences 0). Elementwise atol 1e-12 + rtol 1e-10.
`benchmarks/cross_binding/tests/test_s17a_published.py:test_published_profile`

## Catalog note

Reflectance or transmittance from raw references through the shared n4m_estimator_* role API, available since project 1.5.2 with ABI 2.24.0 unchanged: R = scale (X - D) / (W - D) per column, with W the white (or reference radiance) spectrum and D the optional dark spectrum, both parameters of the input width. as_percent sets scale = 100. Columns whose W - D is not finite and positive give NaN. clip=unit_interval clips the fractional result to [0,1] before unit conversion (default none: the unclipped ratio); preset=plantcv sets it (PlantCV 4.7 calibrate). Width-only WTD1 state; N4ME replays the references.


_See also_: [methods index](index.md).