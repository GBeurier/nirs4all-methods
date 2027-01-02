# `detector_noise` — Photodetector noise in electrons

_Python_ `n4m.roles.DetectorNoise` · _Catalogue ID_ `augmentation.noise.detector_noise`

## API surface

**C ABI:** no standalone exported symbol is declared for this method.

**Python (source-verified):** [`DetectorNoise(*, signal='absorbance', reference_electrons=1000000, dark_electrons=0, shot_noise=True, read_noise=100, flicker_noise=0, flicker_exponent=1, full_well=0, adc_bits=0, seed=None)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L1787).

```python
from n4m.roles import DetectorNoise

X_aug = DetectorNoise().augment(X_train)
```

Use one sample per row.

**R (source-verified):** [`n4m_detector_noise(signal = "absorbance", reference_electrons = 1000000.0, dark_electrons = 0.0, shot_noise = TRUE, read_noise = 100.0, flicker_noise = 0.0, flicker_exponent = 1.0, full_well = 0.0, adc_bits = 0L, seed = NULL)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L807).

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

**JavaScript / WASM (source-verified):** [`DetectorNoise.augment(X_train)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L1818).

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

Each channel becomes a count of electrons. The steps follow the linear camera model of EMVA 1288:

1. The light and the dark current give a mean count, and the shot noise draws a Poisson number with this mean.
2. Normal read noise is added, then 1/f noise that links neighbouring channels.
3. The count is limited to the full well and rounded to the steps of the converter.
4. The mean dark count is taken off, and the count is divided by the count of the white reference.

For absorbance, a count below one electron is set to one before the logarithm. `reference_electrons` therefore
sets the largest absorbance that can come out.

Let $T_{ij}$ be the transmittance or reflectance of channel $j$ in spectrum $i$, or $10^{-A_{ij}}$ for an
absorbance $A_{ij}$. $N_0$ is `reference_electrons` and $D$ is `dark_electrons`. The count is

$$
n_{ij}=\operatorname{Poisson}(N_0T_{ij}+D)+\sigma_rZ_{ij}+F_{ij},
$$

with $Z_{ij}$ standard normal and $\sigma_r$ `read_noise`. Its variance without $F$ is $N_0T_{ij}+D+\sigma_r^2$. The
noise of an absorbance is then close to $\sqrt{N_0T+D+\sigma_r^2}/(\ln(10)\,N_0T)$.

$F$ is the noise of Timmer and König, for channels read one after the other:

$$
F_{ij}=\sigma_f\sum_{k=1}^{p}q_k\Bigl(a_{ik}\cos\frac{\pi jk}{p}+b_{ik}\sin\frac{\pi jk}{p}\Bigr),\qquad
q_k^2=\frac{k^{-\beta}}{\sum_{m=1}^{p}m^{-\beta}},
$$

where $p$ is the number of channels, $j$ counts from zero, $a_{ik}$ and $b_{ik}$ are standard normal, $\sigma_f$ is
`flicker_noise` and $\beta$ is `flicker_exponent`. The expected mean square of $F$ is $\sigma_f^2$.

With a full well $W$, the count is limited to $[0,W]$. With $B$ bits, it is rounded to a multiple of $W/(2^B-1)$. The
output is $T'=(n-D)/N_0$ or $A'=-\log_{10}T'$.

### Appropriate uses

Add the noise of a photodetector to spectra, from a count of electrons: shot, dark, read and 1/f noise, saturation and the steps of the converter.

### Limits and validation

Use when the noise must depend on the light as in an instrument: dark channels get much more noise in
absorbance than bright ones. Set `reference_electrons` to the electrons collected from the white reference in one
channel. With shot noise alone, the signal-to-noise ratio of the white reference is the square root of this number.

The noise of the reference scan itself is not added. Use `gaussian_noise` for noise that follows the spread of each
spectrum. Dark current is a mean of `dark_electrons` with its own shot noise, taken off after the measurement.

With the same seed, simulated counts agree with NumPy 2.4.6 for Poisson and normal draws, saturation and rounding. The distribution and variance agree with GalSim 2.8.5 on 40,000 draws at three light levels. The flicker noise agrees with an inverse Fourier transform in NumPy to within $8.5\times10^{-14}$ electrons. Its structure function agrees with colorednoise 2.2.0 to within 3 percent.

### Implementation

The calculation is implemented in `cpp/src/core/augmentation/noise/detector_noise.cpp`.

### Sources and provenance

https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/augmentation/noise/detector_noise.cpp; https://github.com/GBeurier/nirs4all-methods/blob/main/parity/synthesis_reference.py; https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/tests/test_synthesis_references.py

## Qualification

Comparison with numpy.random.Generator poisson and standard_normal, numpy.fft.irfft, numpy.clip and numpy.rint 2.4.6.

The check uses the EMVA 1288 linear camera model and the same PCG64 seed for the noise draws.

`bindings/python/tests/test_synthesis_references.py:test_detector_noise_numpy`

## Catalog note

Add the noise of a photodetector: shot, dark, read and 1/f noise in electrons, saturation and quantisation. X holds absorbance, or transmittance or reflectance.


_See also_: [methods index](index.md).