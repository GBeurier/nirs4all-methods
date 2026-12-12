# `pp_to_absorbance` — Reflectance/transmittance-to-absorbance conversion

_Group_: **Preprocessing** · _C ABI_: `n4m_transform_to_absorbance_*`

## Description

A = -log10(max(R, epsilon)). Optional %-scaling.

## Parameters

| Name | Type | Default |
|------|------|---------|
| `is_percent` | `bool` | `False` |
| `epsilon` | `float` | `1e-10` |
| `clip_negative` | `bool` | `True` |

## API and bindings

**C ABI (ABI 2):** [`n4m_transform_to_absorbance_create`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/signal_conversion.h#L13) · [`n4m_transform_to_absorbance_destroy`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/signal_conversion.h#L16) · [`n4m_transform_to_absorbance_transform`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/signal_conversion.h#L18). Use the linked public header for the exact signature, configuration, and result handles.

**Python (verified public re-export):**

```python
from n4m.transform.signal_conversion import ToAbsorbance
```

Source signature: [`ToAbsorbance(is_percent: bool = False, epsilon: float = 1e-10, clip_negative: bool = True)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/_impl/preprocessing.py#L580).

**R:** no current source-verified entry point was found for this catalog method.

**MATLAB / Octave:** no current source-verified entry point was found for this catalog method.

## Explanations

### Bibliographic source

Beer (1852), *Bestimmung der Absorption des rothen Lichts in farbigen Flüssigkeiten*, Annalen der Physik 162(5), 78–88, https://doi.org/10.1002/andp.18521620505.

### Mathematical principle

Percent inputs are first divided by 100. The operator then computes $A=-\log_{10}(\max(v,\epsilon))$ on the fraction $v$, flooring values below `epsilon` (negative values included) before the logarithm. `clip_negative` is kept for compatibility and does not change the result, because the floor applies in either setting.

### Appropriate uses

Converting reflectance or transmittance into a log scale closer to additive optical density before calibration.

### Limits and validation

The transform assumes correct input units and positive signals. The floor hides invalid measurements: a zero or negative signal returns the finite absorbance of `epsilon`, not an error. Reflectance absorbance is an empirical pseudo-absorbance rather than a guaranteed Beer–Lambert quantity.

### Implementation

`n4m.transform.signal_conversion.ToAbsorbance` uses `n4m_transform_to_absorbance_*`; unit handling and guards are in `signal_conversion/to_absorbance.c`. Primary reference: Python `astropy.units` decadic logarithmic unit (`u.Dex`, astropy 7.2.0, established package) applied to the floored fraction and negated, percent inputs converted with `u.percent`: max abs difference 4.4e-16 over `is_percent` × `epsilon` (1e-10 to 0.15) × `clip_negative`, including transmittance at or below zero. Divergence: stock astropy has no floor (a signal at or below zero gives −inf or NaN), so the floor is applied by the caller and the unfloored form is a secondary with status `known-divergence`. External-reference parity (project 1.5.2, parity/spectral_conversions): photobiology `T2A` within 3e-15 relative. Parity test: `benchmarks/cross_binding/tests/test_published_references_conversion.py::test_to_absorbance_matches_floored_astropy_dex`.

The ABI-2 implementation is the `n4m_transform_to_absorbance_*` lifecycle in libn4m.

### Sources and provenance

https://doi.org/10.1002/andp.18521620505; https://pypi.org/project/astropy/; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/preprocessing/signal_conversion/to_absorbance.c


---

_See also_: [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)