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

Savorani, F., Tomasi, G. & Engelsen, S. B. (2010). icoshift: A versatile tool for the rapid
alignment of 1D NMR spectra. Journal of Magnetic Resonance 202(2), 190-202.
[DOI](https://doi.org/10.1016/j.jmr.2009.11.012).

### Mathematical principle

Compare each interval with its reference by correlation over candidate shifts, then apply the winning shift inside the interval. Replicate interval endpoints when the shifted index falls outside the interval. By default, align every interval with the manual lag bound, including the final interval.

For an interval of length $L$, evaluate the zero-padded cross-product $\sum_j r_j x_{j+k}$
over admissible integer shifts $k$. Terms with shifted indices outside the interval
contribute zero, and the first maximum in ascending shift order wins. For the winning shift,
return $y_j=x_{\min(L-1,\max(0,j+k))}$. A positive $k$ moves spectral content to lower
channel indices.

### Appropriate uses

Align corresponding spectral bands by estimating an integer shift for each wavelength interval.

Use for fast correction of piecewise-constant channel shifts when peak order is stable. Independent intervals can create seams, and weak intervals yield unstable correlations. With manual lag bounds, every interval being aligned must be longer than `max_shift`.

### Limits and validation

The authors' toolbox and the independent SciPy cross-correlation composition still agree with
the matched default. pyicoshift matched exactly on all four
<a href="../divergence-register.html#icoshift-pyicoshift-tail-and-shifts">explicit-window fixtures</a>
and the <a href="../divergence-register.html#icoshift-pyicoshift-whole-spectrum">whole-spectrum fixture</a>.

### Implementation

The generic transformer stores the provided reference spectrum or the calibration mean and
applies the interval alignment to later spectra. [Native
implementation](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/c_api/c_api_advanced.cpp).

To reproduce the primary, the authors' `icoshift.m` 3.0 in GNU Octave 10.3.0, use
`tail_mode=align` and `lag_bounds=manual`. Match its explicit consecutive intervals, integer
`max_shift` and reference spectrum, with previous-point filling in the toolbox.

To reproduce Python pyicoshift 0.0.3 on explicit consecutive end-exclusive windows, use
`tail_mode=keep_last` and `lag_bounds=manual` with matching `max_shift`. For its
whole-spectrum mode, set `interval_size` to the spectrum width, `tail_mode=align` and
`lag_bounds=half_interval`.

The ABI-2 implementation is the `n4m_transform_icoshift_align_*` lifecycle in libn4m.

### Sources and provenance

https://doi.org/10.1016/j.jmr.2009.11.012; https://sid.erda.dk/share_redirect/ahniduE2Fz/icoshift%203.0.zip; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/c_api/c_api_advanced.cpp


---

_See also_: [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)