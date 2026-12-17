# `reflectance_from_references` — n4m.transform.signal_conversion.reflectance_from_references

_Namespace_: **`n4m.transform.signal_conversion`** · _Fully-qualified_: `n4m.transform.signal_conversion.reflectance_from_references` · _Catalog id_: `preprocessing.signal_conversion.reflectance_from_references`

## API surface

**C ABI:** no standalone exported symbol is declared for this method.

**Python (verified public re-export):** `from n4m.roles import ReflectanceFromReferences`

**Signature:** [`ReflectanceFromReferences(*, white_reference = None, dark_reference = (), as_percent = False, clip = 'none', preset = 'none')`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L6797)

**R (source-verified):** [`n4m_reflectance_from_references(white_reference = NULL, dark_reference = c(), as_percent = FALSE, clip = "none", preset = "none")`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R).

```r
library(n4m)
result <- n4m_reflectance_from_references()
```

**MATLAB / Octave** · [Usage example](https://methods.nirs4all.org/methods/preprocessing_signal_conversion_reflectance_from_references.html#panel-matlab) · [Binding source](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/RolePipeline.m)

### Parameters

| Name | Type | Default |
|---|---|---|
| `white_reference` | `—` | `None` |
| `dark_reference` | `—` | `()` |
| `as_percent` | `—` | `False` |
| `clip` | `—` | `'none'` |
| `preset` | `—` | `'none'` |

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