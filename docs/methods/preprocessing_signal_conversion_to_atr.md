# `to_atr` — n4m.transform.signal_conversion.to_atr

_Namespace_: **`n4m.transform.signal_conversion`** · _Fully-qualified_: `n4m.transform.signal_conversion.to_atr` · _Catalog id_: `preprocessing.signal_conversion.to_atr`

## API surface

**C ABI:** no standalone exported symbol is declared for this method.

**Python (source-verified):** [`ToAtr(*, crystal_index=2.42, sample_index=1.5, angle=45, reflections=1, polarization='unpolarized', path_length=1)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L7389).

```python
from n4m.roles import ToAtr

model = ToAtr()
model.fit(X_train, axis=axis)
transformed = model.transform(X_new)
```

Use one sample per row. List wavelengths in column order. Keep the same columns for new samples in X_new.

**R (source-verified):** [`n4m_to_atr(crystal_index = 2.42, sample_index = 1.5, angle = 45.0, reflections = 1.0, polarization = "unpolarized", path_length = 1.0)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L1881).

```r
library(n4m)
spec <- n4m_to_atr()
fit <- n4m_estimator_fit(spec, X_train, axis = wavelengths)
transformed <- n4m_estimator_transform(fit, X_new)
```

Use training and new spectra with the same columns in the same order. Supply increasing wavelengths in nm.

**MATLAB / Octave (source-verified):** [`n4m.RolePipeline(steps, featureNames, options)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/RolePipeline.m).

```matlab
addpath('bindings/matlab');
step = struct('method_id', 'preprocessing.signal_conversion.to_atr');
model = n4m.RolePipeline({step});
model.fit(X_train, [], struct('axis', wavelengths));
transformed = model.transform(X_new);
model.close();
```

Use training and new spectra with the same columns in the same order. Supply increasing wavelengths in nm.

**JavaScript / WASM (source-verified):** [`ToAtr.fit(X_train, undefined, { axis })`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L8055).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const model = new n4m.ToAtr();
let transformed;
try {
  model.fit(X_train, undefined, { axis });
  transformed = model.transform(X_new);
} finally {
  model.dispose();
}
```

Use matrices with rows, cols and a row-major Float64Array named data. Use one sample per row. List wavelengths in column order. Keep the same columns for new samples in X_new.

**Rust (source-verified):** [`n4m::roles::Estimator::new`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/rust/n4m/src/roles.rs).

```rust
use n4m::Context;
use n4m::roles::{Estimator, FitInputs};

let ctx = Context::new()?;
let id = "preprocessing.signal_conversion.to_atr";
let inputs = FitInputs::new(x).axis(&wavelengths);
let mut model = Estimator::new(&ctx, id, None)?;
model.fit(&ctx, &inputs)?;
let transformed = model.transform(&ctx, x_new)?;
```

Represent matrices with n4m::MatrixRef. x contains one sample per row. Give wavelengths in nm in column order. Keep the same column order for new samples in x_new.

### Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `crystal_index` | `double` | `2.42` | Refractive index of the crystal. The default is diamond. Zinc selenide is about 2.4, silicon 3.4 and germanium 4.0. Minimum `1.0`. |
| `sample_index` | `double` | `1.5` | Refractive index of the sample, the same at all wavelengths. Most organic materials are near 1.5. Minimum `1.0`. |
| `angle` | `double` | `45.0` | Incidence angle from the normal, strictly between 0 and 90 degrees. Total reflection is required. |
| `reflections` | `double` | `1.0` | Positive number of internal reflections. |
| `polarization` | `enum` | `"unpolarized"` | Polarization of the light, perpendicular (s) or parallel (p) to the plane of incidence. Values are `unpolarized`, `s`, `p`. |
| `path_length` | `double` | `1.0` | Positive path length of the transmission measurement in mm. The wavelength axis is supplied in nm. |

## Explanations

### Bibliographic source

Harrick, N. J. and du Pré, F. K. (1966). Effective thickness of bulk materials and of thin films for internal reflection spectroscopy. Applied Optics 5(11), 1739-1743. [DOI](https://doi.org/10.1364/AO.5.001739). Exact reflectance: Byrnes, S. J. (2016). Multilayer optical calculations. [arXiv](https://arxiv.org/abs/1603.02720).

### Mathematical principle

For crystal and sample indices $n_1,n_2$, let $r=n_2/n_1$. Convert wavelength $\lambda$ from nm to mm. For incidence angle $\theta$, Harrick and du Pré give the effective thicknesses $d_s=\lambda r\cos\theta/[\pi n_1(1-r^2)\sqrt{\sin^2\theta-r^2}]$ and $d_p=d_s(2\sin^2\theta-r^2)/[(1+r^2)\sin^2\theta-r^2]$. Use their mean for unpolarized light. Multiply transmission absorbance by $Nd/L$ for $N$ reflections and path length $L$ in mm.

### Appropriate uses

Comparison of transmission and ATR spectra of a thick sample in contact with the crystal.

### Limits and validation

First order in the absorption, with one constant index for the sample. Strong bands distort real ATR spectra. Settings without total reflection are refused.

### Implementation

Provide wavelengths in nm and the incidence angle in degrees. The angle must lie strictly between 0 and 90 degrees and satisfy $\sin\theta>n_2/n_1$.

### Sources and provenance

https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/preprocessing/signal_conversion/attenuated_total_reflection.cpp; https://github.com/GBeurier/nirs4all-methods/blob/main/parity/synthesis_reference.py; https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/tests/test_synthesis_references.py

## Qualification

Comparison with tmm.coh_tmm 0.2.0.

The comparison used sample extinction coefficients below 1e-5. Unpolarized light was represented by the mean of the two absorbances.

## Catalog note

Convert the absorbance of a sample in transmission to the absorbance of an attenuated total reflection measurement of the same thick sample. First order in the absorption.


_See also_: [methods index](index.md).