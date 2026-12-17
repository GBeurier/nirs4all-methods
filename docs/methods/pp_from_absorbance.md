# `pp_from_absorbance` — Absorbance-to-reflectance/transmittance conversion

_Group_: **Preprocessing** · _C ABI_: `n4m_transform_from_absorbance_*`

## Description

R = 10**(-A), optionally returned as percent.

## Parameters

| Name | Type | Default |
|------|------|---------|
| `is_percent` | `bool` | `False` |

## API and bindings

**C ABI (ABI 2):** [`n4m_transform_from_absorbance_create`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/signal_conversion.h#L25) · [`n4m_transform_from_absorbance_destroy`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/signal_conversion.h#L27) · [`n4m_transform_from_absorbance_transform`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/signal_conversion.h#L29). Use the linked public header for the exact signature, configuration, and result handles.

**Python (verified public re-export):**

```python
from n4m.transform.signal_conversion import FromAbsorbance
```

Source signature: [`FromAbsorbance(is_percent: bool = False)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/_impl/preprocessing.py#L610).

**R** · [Usage example](https://methods.nirs4all.org/methods/pp_from_absorbance.html#panel-r) · [Binding source](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L1759)

**MATLAB / Octave** · [Usage example](https://methods.nirs4all.org/methods/pp_from_absorbance.html#panel-matlab) · [Binding source](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/RolePipeline.m)

## Explanations

### Bibliographic source

Beer (1852), *Bestimmung der Absorption des rothen Lichts in farbigen Flüssigkeiten*, Annalen der Physik 162, 78–88, https://doi.org/10.1002/andp.18521620505.

### Mathematical principle

The inverse base-10 absorbance relation is applied element-wise: $R=10^{-A}$ (or $T=10^{-A}$). With `is_percent`, the result is additionally multiplied by 100.

### Appropriate uses

Returning log-transformed spectra to fractional or percent reflectance/transmittance units.

### Limits and validation

The formula cannot distinguish reflectance from transmittance and assumes base-10 absorbance. Large negative or positive values can overflow or underflow.

### Implementation

`n4m.transform.signal_conversion.FromAbsorbance` wraps `n4m_transform_from_absorbance_*`; the power transform is in `signal_conversion/from_absorbance.c`. External-reference parity (project 1.5.2, parity/spectral_conversions): photobiology `A2T` within 2e-15 relative.

The ABI-2 implementation is the `n4m_transform_from_absorbance_*` lifecycle in libn4m.

### Sources and provenance

https://doi.org/10.1002/andp.18521620505; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/preprocessing/signal_conversion/from_absorbance.c

## Qualification

Primary reference: chemotools.physics.IntensityConversion (absorbance to transmittance) 0.0.0+c7a53094c3.
Fractional transmittance. Finite absorbance and fractional output.

[Package source or manual](https://chemotools.org/methods/generated/chemotools.physics.IntensityConversion.html)

Direct fit_transform with the documented input_unit and output_unit.

- Secondary: Octave power 10.3.0 (`equivalent-on-domain`). Positive spectra on a uniform grid, row-wise operation.

- Secondary: base::^ 4.3.3 (`equivalent-on-domain`). Positive spectra on a uniform grid, row-wise operation.

- Secondary: numpy power 2.4.6 (`equivalent-on-domain`). Positive spectra on a uniform grid, row-wise operation.

Three seeded 5 × 8 arrays per direction.
Complete held-out array.

Elementwise atol 1e-12 + rtol 1e-10. Three of three pass in this direction; maximum absolute 1.11023e-16 and relative 4.28483e-16.
`benchmarks/cross_binding/tests/test_s20b_published.py:test_absorbance`


---

_See also_: [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)