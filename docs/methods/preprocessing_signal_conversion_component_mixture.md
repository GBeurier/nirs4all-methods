# `component_mixture` — n4m.transform.signal_conversion.component_mixture

_Namespace_: **`n4m.transform.signal_conversion`** · _Fully-qualified_: `n4m.transform.signal_conversion.component_mixture` · _Catalog id_: `preprocessing.signal_conversion.component_mixture`

## API surface

**C ABI:** no standalone exported symbol is declared for this method.

**Python (source-verified):** [`ComponentMixture(*, wavelengths=None, band_centers=None, band_sigmas=None, band_amplitudes=None, band_gammas=(), band_components=(), band_scale='peak')`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L7491).

```python
from n4m.roles import ComponentMixture

model = ComponentMixture(
    wavelengths=wavelengths,
    band_centers=[1450.0, 1940.0],
    band_sigmas=[30.0, 45.0],
    band_amplitudes=[0.6, 1.0],
)
model.fit(X_train)
transformed = model.transform(X_new)
```

X_train holds one concentration for each sample. With several components, give the component of each band in band_components. Keep the same columns for new samples in X_new.

**R (source-verified):** [`n4m_component_mixture(wavelengths = NULL, band_centers = NULL, band_sigmas = NULL, band_amplitudes = NULL, band_gammas = c(), band_components = c(), band_scale = "peak")`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L1887).

```r
library(n4m)
spec <- n4m_component_mixture(
  wavelengths = wavelengths,
  band_centers = c(1450, 1940),
  band_sigmas = c(30, 45),
  band_amplitudes = c(0.6, 1)
)
fit <- n4m_estimator_fit(spec, X_train)
transformed <- n4m_estimator_transform(fit, X_new)
```

X_train holds one concentration for each sample. With several components, give the component of each band in band_components.

**MATLAB / Octave (source-verified):** [`n4m.RolePipeline(steps, featureNames, options)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/RolePipeline.m).

```matlab
addpath('bindings/matlab');
step = struct('method_id', 'preprocessing.signal_conversion.component_mixture');
step.params = struct( ...
    'wavelengths', wavelengths, ...
    'band_centers', [1450 1940], ...
    'band_sigmas', [30 45], ...
    'band_amplitudes', [0.6 1]);
model = n4m.RolePipeline({step});
model.fit(X_train, []);
transformed = model.transform(X_new);
model.close();
```

X_train holds one concentration for each sample. With several components, give the component of each band in band_components.

**JavaScript / WASM (source-verified):** [`ComponentMixture.fit(X_train)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L8072).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const model = new n4m.ComponentMixture({
  wavelengths,
  band_centers: [1450.0, 1940.0],
  band_sigmas: [30.0, 45.0],
  band_amplitudes: [0.6, 1.0],
});
let transformed;
try {
  model.fit(X_train);
  transformed = model.transform(X_new);
} finally {
  model.dispose();
}
```

Use matrices with rows, cols and a row-major Float64Array named data. X_train holds one concentration for each sample. With several components, give the component of each band in band_components. Keep the same columns for new samples in X_new.

**Rust (source-verified):** [`n4m::roles::Estimator::new`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/rust/n4m/src/roles.rs).

```rust
use n4m::Context;
use n4m::roles::{Estimator, FitInputs, Params};

let ctx = Context::new()?;
let id = "preprocessing.signal_conversion.component_mixture";
let inputs = FitInputs::new(x);
let mut params = Params::new(&ctx, id)?;
params.set_double_array("wavelengths", &wavelengths)?;
params.set_double_array("band_centers", &[1450.0, 1940.0])?;
params.set_double_array("band_sigmas", &[30.0, 45.0])?;
params.set_double_array("band_amplitudes", &[0.6, 1.0])?;
let mut model = Estimator::new(&ctx, id, Some(&params))?;
model.fit(&ctx, &inputs)?;
let transformed = model.transform(&ctx, x_new)?;
```

Represent matrices with n4m::MatrixRef. x holds one concentration for each sample. With several components, give the component of each band in band_components. Keep the same column order for new samples in x_new.

### Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `wavelengths` | `double_array` (required) | `—` | Channels of the output, strictly increasing or strictly decreasing. Any unit, the same as the bands. |
| `band_centers` | `double_array` (required) | `—` | Center of each band. |
| `band_sigmas` | `double_array` (required) | `—` | Gaussian standard deviation of each band. The full width at half maximum is 2.355 times larger. |
| `band_amplitudes` | `double_array` (required) | `—` | Height or area of each band for a concentration of one, see `band_scale`. |
| `band_gammas` | `double_array` | `[]` | Lorentzian half width at half maximum of each band. Empty means pure Gaussian bands. |
| `band_components` | `int_array` | `[]` | Component of each band, as a column of the concentrations counted from zero. Empty means one component. |
| `band_scale` | `enum` | `"peak"` | The amplitude is the height at the center of the band, or the area under the band. Values are `peak`, `area`. |

## Explanations

### Bibliographic source

Al Azah, M. and Chandler-Wilde, S. N. (2021). Computation of the complex error function using modified trapezoidal rules. SIAM Journal on Numerical Analysis 59(5), 2346-2367. [DOI](https://doi.org/10.1137/20M1373037). The Voigt profile with the parameters of [SciPy](https://doi.org/10.1038/s41592-019-0686-2). Cross-check with the HITRAN tools: Kochanov, R. V. et al. (2016). Journal of Quantitative Spectroscopy and Radiative Transfer 177, 15-30. [DOI](https://doi.org/10.1016/j.jqsrt.2016.03.005).

### Mathematical principle

Each row gives the concentrations of the components. Multiply each component spectrum by its concentration and add the results. At offset $x$ from its centre, a unit-area Voigt band is $V(x)=\operatorname{Re}w((x+i\gamma)/(\sigma\sqrt{2}))/(\sigma\sqrt{2\pi})$, where $w$ is the Faddeeva function. For amplitude $a$, use $aV(x)/V(0)$ with `band_scale="peak"` and $aV(x)$ with `band_scale="area"`. Zero Lorentzian width gives a Gaussian. Zero Gaussian width gives a Lorentzian. At least one width must be positive.

### Appropriate uses

Spectra of known composition for teaching, tests and simulation.

### Limits and validation

No interaction between components and no scattering. Results on simulated spectra do not show that a model works on measured ones.

### Implementation

The kernel computes the component spectra when it is fitted. The state holds the bands and the axis, and the fit result gives the axis and the component spectra.

### Sources and provenance

https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/preprocessing/signal_conversion/component_mixture.cpp; https://github.com/GBeurier/nirs4all-methods/blob/main/parity/synthesis_reference.py; https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/tests/test_synthesis_references.py

## Qualification

Comparison with scipy.special.voigt_profile for every band, NumPy product with the concentrations 1.17.1.

Gaussian, Lorentzian and Voigt bands, scaled by their peak or by their area, one or more bands for each component.

## Catalog note

Make the spectra of mixtures: each row of X holds the concentrations of a sample, and the output is their product with the spectra of the components, each a sum of Voigt bands. The Beer-Lambert law for a path of one unit.


_See also_: [methods index](index.md).