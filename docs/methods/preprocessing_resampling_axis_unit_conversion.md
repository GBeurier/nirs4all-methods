# `axis_unit_conversion` — n4m.transform.resampling.axis_unit_conversion

_Namespace_: **`n4m.transform.resampling`** · _Fully-qualified_: `n4m.transform.resampling.axis_unit_conversion` · _Catalog id_: `preprocessing.resampling.axis_unit_conversion`

## API surface

**C ABI:** no standalone exported symbol is declared for this method.

**Python (source-verified):** [`AxisUnitConversion(*, source_unit='nm', target_unit='cm-1', spectral_density=False)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L6142).

```python
from n4m.roles import AxisUnitConversion

model = AxisUnitConversion()
model.fit(X_train, axis=axis)
transformed = model.transform(X_new)
```

Use one sample per row. List wavelengths in column order. Keep the same columns for new samples in X_new.

**R (source-verified):** [`n4m_axis_unit_conversion(source_unit = "nm", target_unit = "cm-1", spectral_density = FALSE)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L1621).

```r
library(n4m)
spec <- n4m_axis_unit_conversion()
fit <- n4m_estimator_fit(spec, X_train, axis = wavelengths)
transformed <- n4m_estimator_transform(fit, X_new)
```

Use training and new spectra with the same columns in the same order. Supply increasing wavelengths in nm.

**MATLAB / Octave (source-verified):** [`n4m.RolePipeline(steps, featureNames, options)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/RolePipeline.m).

```matlab
addpath('bindings/matlab');
step = struct('method_id', 'preprocessing.resampling.axis_unit_conversion');
model = n4m.RolePipeline({step});
model.fit(X_train, [], struct('axis', wavelengths));
transformed = model.transform(X_new);
model.close();
```

Use training and new spectra with the same columns in the same order. Supply increasing wavelengths in nm.

**JavaScript / WASM (source-verified):** [`AxisUnitConversion.fit(X_train, undefined, { axis })`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L6692).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const model = new n4m.AxisUnitConversion();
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
let id = "preprocessing.resampling.axis_unit_conversion";
let inputs = FitInputs::new(x).axis(&wavelengths);
let mut model = Estimator::new(&ctx, id, None)?;
model.fit(&ctx, &inputs)?;
let transformed = model.transform(&ctx, x_new)?;
```

Represent matrices with n4m::MatrixRef. x contains one sample per row. Give wavelengths in nm in column order. Keep the same column order for new samples in x_new.

### Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `source_unit` | `enum` | `"nm"` | Unit in which the supplied spectral coordinates are expressed. Values are `nm`, `um`, `cm-1`. |
| `target_unit` | `enum` | `"cm-1"` | Wavelength or wavenumber unit requested for the output coordinates. Values are `nm`, `um`, `cm-1`. |
| `spectral_density` | `bool` | `false` | Apply the coordinate-change Jacobian to density values when converting the axis. |

## Explanations

### Bibliographic source

IUPAC (2007), *Quantities, Units and Symbols in Physical Chemistry* (Green Book), 3rd ed., section 2.7: wavenumber $\tilde\nu=1/\lambda$ in vacuum; spectral densities transform with $|d\lambda/d\tilde\nu|$; https://doi.org/10.1039/9781847557889.

### Mathematical principle

Axis values are converted between nm, µm and cm⁻¹ with the exact constants $\tilde\nu[\mathrm{cm^{-1}}]=10^7/\lambda[\mathrm{nm}]=10^4/\lambda[\mu m]$ and $\lambda[\mathrm{nm}]=1000\,\lambda[\mu m]$; columns are permuted so the converted axis is strictly ascending. Values are unchanged unless `spectral_density`, which multiplies a density per source unit by the Jacobian $|dx_{source}/dx_{target}|$ (for nm to cm⁻¹, $\lambda^2/10^7$).

### Appropriate uses

Opening FT-NIR spectra recorded in cm⁻¹ in software that expects nm (or the reverse) before resampling to the target grid.

### Limits and validation

Wavelengths are taken as vacuum wavelengths: no air-to-vacuum correction is applied (about 0.03 %, 0.7 nm at 2500 nm). Absorbance, reflectance, transmittance and counts are per point and must not use `spectral_density`; radiance and irradiance per unit wavelength must. The converted grid is no longer evenly spaced. Axis values must be finite, positive and distinct.

### Implementation

The native `preprocessing.resampling.axis_unit_conversion` transformer is exposed as AxisUnitConversion in Python and JS and as n4m_axis_unit_conversion in R; its state is the source axis and the converted axis is the fit result entry `axis` (project 1.5.2, ABI 2.24.0 unchanged).

### Sources and provenance

https://doi.org/10.1039/9781847557889; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/preprocessing/resampling/axis_unit_conversion.cpp; https://github.com/GBeurier/nirs4all-methods/blob/main/parity/spectral_conversions/generate.py

## Qualification

Primary reference: astropy.units.spectral (direct quantity conversion) 7.2.0.
Positive distinct axes in nm, µm and cm⁻¹; intensities permuted with the ascending target axis. Density coverage is restricted to direct nm ↔ µm unit conversion.

[Package source or manual](https://docs.astropy.org/en/stable/units/equivalencies.html#spectral-units)

Astropy converts quantities through its spectral equivalency; output columns are sorted with the converted axis.

Unsorted four-channel axes, all six axis directions and both wavelength-density directions.
Ascending converted axis and all reordered intensities.

Elementwise atol 1e-12 + rtol 1e-10. Eight of eight pass; maximum absolute 1.81899e-12 and relative 2.16341e-16.
`benchmarks/cross_binding/tests/test_s20b_published.py:test_axis_conversion`

## Catalog note

Spectral axis unit conversion between vacuum wavelengths (nm, um) and wavenumbers (cm-1) through the shared n4m_estimator_* role API, available since project 1.5.2 with ABI 2.24.0 unchanged. Fit takes the source axis; transform permutes columns so the converted axis is strictly ascending, published as the fit result entry axis (with source_columns). Values are unchanged unless spectral_density, which multiplies by the Jacobian |d source / d target| for densities per axis unit. No air-to-vacuum correction. Axis values must be finite, positive and distinct; same units only sort the axis.


_See also_: [methods index](index.md).