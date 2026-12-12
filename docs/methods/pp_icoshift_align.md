# `pp_icoshift_align` — Interval correlation optimized shifting (icoshift)

_Group_: **Signal transforms** · _C ABI_: `n4m_transform_icoshift_align_*`

## Description

Interval correlation shifting with fixed-size intervals.

## Parameters

| Name | Type | Default |
|------|------|---------|
| `reference` | `—` | `None` |
| `interval_size` | `int` | `32` |
| `max_shift` | `int` | `5` |

## API and bindings

**C ABI (ABI 2):** [`n4m_transform_icoshift_align_create`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/alignment.h#L26) · [`n4m_transform_icoshift_align_destroy`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/alignment.h#L29) · [`n4m_transform_icoshift_align_fit`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/alignment.h#L31) · [`n4m_transform_icoshift_align_is_fitted`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/alignment.h#L36) · [`n4m_transform_icoshift_align_transform`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/alignment.h#L33). Use the linked public header for the exact signature, configuration, and result handles.

**Python (verified public re-export):**

```python
from n4m.transform.alignment import IcoshiftAlignment
```

Source signature: [`IcoshiftAlignment(reference = None, interval_size: int = 32, max_shift: int = 5)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/_impl/advanced.py#L414).

**R:** no current source-verified entry point was found for this catalog method.

**MATLAB / Octave:** no current source-verified entry point was found for this catalog method.

## Explanations

### Bibliographic source

Savorani, F., Tomasi, G. & Engelsen, S. B. (2010), *icoshift: A versatile tool for the rapid alignment of 1D NMR spectra*, Journal of Magnetic Resonance 202(2), 190–202, https://doi.org/10.1016/j.jmr.2009.11.012.

### Mathematical principle

The axis is cut into consecutive intervals of `interval_size` channels, the remainder forming a shorter last interval. In each interval, every row x and the reference segment t are compared at the integer shifts k = −`max_shift` … `max_shift` by the zero-padded cross-product Σ_j x[j+k]·t[j] over the indices inside the interval (the FFT cross-correlation of the authors' code, whose division by the segment norms does not change the maximiser). The first maximum is kept (the most negative shift on a tie; an all-zero segment gives −`max_shift`), and the segment becomes y[j] = x[clamp(j+k)]: the content moves by k channels and the vacated edge repeats the last point. Intervals and rows are independent and the output keeps the input grid.

### Appropriate uses

Fast correction of piecewise-constant local channel shifts when peak order is stable.

### Limits and validation

This implements the authors' fixed-interval mode with a user-defined integer maximum shift and previous-point filling; the automatic shift search, coshift pre-alignment, NaN filling and reference-window options of icoshift 3.0 are not offered. An interval of `max_shift` channels or fewer, the last one included, is refused, as in the authors' code. Independent intervals may create seams and weak intervals yield unstable correlations. Methods releases before 1.7.0 scored the mean-centred, edge-replicated window with the opposite shift sign and differ from this definition.

### Implementation

`n4m.transform.alignment.IcoshiftAlignment` and the generic role use `n4m_transform_icoshift_align_*`; the interval search is in `cpp/src/c_api/c_api_advanced.cpp`. Primary reference: the authors' icoshift.m 3.0 under GNU Octave 10.3, explicit equal intervals, n = `max_shift`, options [0 1 0 NaN 0 0], with Octave's ifft given MATLAB's documented real result for conjugate-symmetric input; identical output (max abs difference 0) on the campaign cases, Gaussian-peak and random-walk spectra. Secondaries: the SciPy correlate composition of the same rule (equivalent) and pyicoshift 0.0.3 (known divergence: it leaves a shorter last interval unshifted and selects other shifts on smooth random-walk spectra).

The ABI-2 implementation is the `n4m_transform_icoshift_align_*` lifecycle in libn4m.

### Sources and provenance

https://doi.org/10.1016/j.jmr.2009.11.012; https://sid.erda.dk/share_redirect/ahniduE2Fz/icoshift%203.0.zip; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/c_api/c_api_advanced.cpp


---

_See also_: [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)