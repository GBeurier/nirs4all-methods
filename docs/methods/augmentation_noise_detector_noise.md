# `detector_noise` — n4m.augmentation.noise.detector_noise

_Namespace_: **`n4m.augmentation.noise`** · _Fully-qualified_: `n4m.augmentation.noise.detector_noise` · _Catalog id_: `augmentation.noise.detector_noise`

## API surface

**C ABI:** no standalone exported symbol is declared for this method.

**Python (source-verified):** [`DetectorNoise(*, signal='absorbance', reference_electrons=1000000, dark_electrons=0, shot_noise=True, read_noise=100, flicker_noise=0, flicker_exponent=1, full_well=0, adc_bits=0, seed=None)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L1793).

```python
from n4m.roles import DetectorNoise

X_aug = DetectorNoise().augment(X_train)
```

Use one sample per row.

**R (source-verified):** [`n4m_detector_noise(signal = "absorbance", reference_electrons = 1000000.0, dark_electrons = 0.0, shot_noise = TRUE, read_noise = 100.0, flicker_noise = 0.0, flicker_exponent = 1.0, full_well = 0.0, adc_bits = 0L, seed = NULL)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L781).

```r
library(n4m)
spec <- n4m_detector_noise()
augmented <- n4m_augment(spec, X_train)
```

Use training spectra only.

**MATLAB / Octave (source-verified):** [`n4m.procedure(method_id, X, params, reference, Y, aux, outputFormat)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/procedure.m).

```matlab
addpath('bindings/matlab');
result = n4m.procedure('augmentation.noise.detector_noise', X_train);
```

Use training spectra only.

**JavaScript / WASM (source-verified):** [`DetectorNoise.augment(X_train)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L1824).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const X_aug = new n4m.DetectorNoise().augment(X_train);
```

Use matrices with rows, cols and a row-major Float64Array named data. Use one sample per row.

**Rust (source-verified):** [`n4m::roles::run_procedure`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/rust/n4m/src/roles.rs).

```rust
use n4m::Context;
use n4m::roles::{FitInputs, run_procedure};

let ctx = Context::new()?;
let id = "augmentation.noise.detector_noise";
let inputs = FitInputs::new(x);
let result = run_procedure(&ctx, id, None, &inputs)?;
let augmented = result.double_matrix("X")?;
```

Represent matrices with n4m::MatrixRef. x contains one sample per row.

### Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `signal` | `enum` | `"absorbance"` | The input holds absorbance, or intensity as transmittance or reflectance relative to the white reference. Values are `absorbance`, `intensity`. |
| `reference_electrons` | `double` | `1000000.0` | Electrons collected in one channel for a transmittance or reflectance of one. Minimum `1.0`. |
| `dark_electrons` | `double` | `0.0` | Mean electrons from the dark current in one channel. Their mean is subtracted, their noise stays. Minimum `0.0`. |
| `shot_noise` | `bool` | `true` | Draw the Poisson noise of the light and of the dark current. |
| `read_noise` | `double` | `100.0` | Standard deviation of the electronic noise in electrons. Minimum `0.0`. |
| `flicker_noise` | `double` | `0.0` | Root mean square of the 1/f noise in electrons. Zero disables it. Minimum `0.0`. |
| `flicker_exponent` | `double` | `1.0` | Exponent of the power spectrum. One gives 1/f noise, zero white noise and two a random walk. Minimum `0.0`. |
| `full_well` | `double` | `0.0` | Electrons where the detector saturates. Zero means no limit. Minimum `0.0`. |
| `adc_bits` | `int` | `0` | Bits of the converter, whose range is the full well. Zero means no rounding. Minimum `0`. Maximum `32`. |
| `seed` | `int` (optional) | `0` | Seed that makes random draws reproducible. Minimum `0`. |

A parameter that a call leaves unset (`None` in Python, `NULL` in R) takes the default of this table.

## Explanations

### Bibliographic source

[EMVA 1288](https://www.emva.org/wp-content/uploads/EMVA1288Linear_4.0Release.pdf), release 4.0 linear (2021), equations 13 and 14. 1/f noise: Timmer, J. and König, M. (1995). On generating power law noise. Astronomy and Astrophysics 300, 707-710. Poisson numbers: Hörmann, W. (1993). Insurance: Mathematics and Economics 12(1), 39-45. [DOI](https://doi.org/10.1016/0167-6687(93)90997-4). Cross-check with GalSim: Rowe, B. T. P. et al. (2015). Astronomy and Computing 10, 121-150. [DOI](https://doi.org/10.1016/j.ascom.2015.02.002).

### Mathematical principle

Turn the light of each channel into electrons, add shot, dark, read and 1/f noise, then saturate and round.

### Appropriate uses

Noise that depends on the light, as in an instrument.

### Limits and validation

The noise of the reference scan is not added. One value of each setting holds for all channels.

### Implementation

The PCG64 stream of a seed gives the Poisson matrix, the read noise matrix, then the 1/f noise, each only when it is used. The first two are the draws of numpy.random.default_rng.

### Sources and provenance

https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/augmentation/noise/detector_noise.cpp; https://github.com/GBeurier/nirs4all-methods/blob/main/parity/synthesis_reference.py; https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/tests/test_synthesis_references.py

## Qualification

The primary reference uses numpy.random.Generator poisson and standard_normal, numpy.fft.irfft, numpy.clip and numpy.rint (composed stock primitives).
The linear camera model of EMVA 1288 with the same PCG64 seed, and the 1/f noise of Timmer and Koenig (1995).

## Catalog note

Add the noise of a photodetector: shot, dark, read and 1/f noise in electrons, saturation and quantisation. X holds absorbance, or transmittance or reflectance.


_See also_: [methods index](index.md).