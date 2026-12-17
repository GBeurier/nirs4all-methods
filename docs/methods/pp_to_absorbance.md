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

**C ABI (ABI 2):** [`n4m_transform_to_absorbance_create`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/signal_conversion.h#L14) · [`n4m_transform_to_absorbance_destroy`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/signal_conversion.h#L17) · [`n4m_transform_to_absorbance_transform`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/signal_conversion.h#L19). Use the linked public header for the exact signature, configuration, and result handles.

**Python (verified public re-export):**

```python
from n4m.transform.signal_conversion import ToAbsorbance
```

Source signature: [`ToAbsorbance(is_percent: bool = False, epsilon: float = 1e-10, clip_negative: bool = True)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/_impl/preprocessing.py#L580).

**R** · [Usage example](https://methods.nirs4all.org/methods/pp_to_absorbance.html#panel-r) · [Binding source](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L1795)

**MATLAB / Octave** · [Usage example](https://methods.nirs4all.org/methods/pp_to_absorbance.html#panel-matlab) · [Binding source](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/RolePipeline.m)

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

`n4m.transform.signal_conversion.ToAbsorbance` uses `n4m_transform_to_absorbance_*`; unit handling and guards are in `signal_conversion/to_absorbance.c`.

The ABI-2 implementation is the `n4m_transform_to_absorbance_*` lifecycle in libn4m.

### Sources and provenance

https://doi.org/10.1002/andp.18521620505; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/preprocessing/signal_conversion/to_absorbance.c

## Qualification

Primary reference: chemotools.physics.IntensityConversion (transmittance to absorbance) 0.0.0+c7a53094c3.
Fractional transmittance. Positive input with inactive floor or explicit epsilon=0; active flooring uses native qualification.

[Package source or manual](https://chemotools.org/methods/generated/chemotools.physics.IntensityConversion.html)

Direct fit_transform with the documented input_unit and output_unit.

- Secondary: Octave log10 10.3.0 (`equivalent-on-domain`). Positive spectra on a uniform grid, row-wise operation.

- Secondary: base::log10 4.3.3 (`equivalent-on-domain`). Positive spectra on a uniform grid, row-wise operation.

- Secondary: numpy log10 2.4.6 (`equivalent-on-domain`). Positive spectra on a uniform grid, row-wise operation.

Three seeded 5 × 8 arrays per direction.
Complete held-out array.

Elementwise atol 1e-12 + rtol 1e-10. Three of three pass in this direction; maximum absolute 4.44089e-16 and relative 2.10176e-16.
`benchmarks/cross_binding/tests/test_s20b_published.py:test_absorbance`

Denominator floor in fraction units on percent inputs, including negative values and zero.
Finite absorbance at the explicit floor.

Exact comparison or explicit floating-point tolerance in the witness.
`bindings/python/tests/test_s20b_analytic_witnesses.py:test_absorbance_floor_in_fractional_units`


---

_See also_: [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)