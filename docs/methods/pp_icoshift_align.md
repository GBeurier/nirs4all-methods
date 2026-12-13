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

Source signature: [`IcoshiftAlignment(reference = None, interval_size: int = 32, max_shift: int = 5)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/_impl/advanced.py#L417).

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

The translated Gaussian-peak case agrees exactly with the stock code under Octave. On two Laplace campaign inputs and the random walks the stock output differs on exactly the row-intervals where Octave's magnitude winner is not the signed winner (max absolute 7.06, 3.71 and 6.18); these remain measured differences. Stock pyicoshift 0.0.3 selects the same lags as the native on every non-final interval of all four fixtures. The unmodified code has not been run under MATLAB.

### Implementation

The generic transformer stores the provided reference spectrum or the calibration mean and
applies the interval alignment to later spectra. [Native
implementation](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/c_api/c_api_advanced.cpp).

Under GNU Octave 10.3.0 the stock icoshift 3.0 code receives its exactly conjugate-symmetric correlation as a complex array with roundoff imaginary parts, and Octave's max then orders by magnitude, so an anticorrelation can win. MATLAB returns a real array for such input. This is a property of the reference runtime, not of the published algorithm. For pyicoshift 0.0.3 use the explicit interval or whole-spectrum profiles in Qualification.

The ABI-2 implementation is the `n4m_transform_icoshift_align_*` lifecycle in libn4m.

### Sources and provenance

https://doi.org/10.1016/j.jmr.2009.11.012; https://sid.erda.dk/share_redirect/ahniduE2Fz/icoshift%203.0.zip; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/c_api/c_api_advanced.cpp

## Qualification

Primary reference: Authors' icoshift.m 3.0.
Finite spectra, explicit consecutive windows longer than max_shift, fixed positive integer max_shift, previous-point filling and aligned last interval. Every row and interval has a separated positive maximum of signed correlation that also maximizes its magnitude.

[Package source or manual](https://sid.erda.dk/share_redirect/ahniduE2Fz/icoshift%203.0.zip)

Unmodified University of Copenhagen icoshift 3.0 under GNU Octave 10.3.0 agrees exactly on the translated Gaussian peaks, where Octave returns a real inverse FFT. On two Laplace campaign inputs and the random walks Octave returns the exactly conjugate-symmetric correlation as a complex array with roundoff imaginary parts, and its max orders by magnitude: the stock output differs from the native exactly on the row-intervals whose magnitude winner is not the signed winner (max absolute 7.0602623, 3.7053278 and 6.1843920). Those fixtures are outside this domain and remain measured differences (register icoshift-stock-octave-ifft). MATLAB returns a real array for conjugate-symmetric input; the unmodified code under MATLAB has not been measured.

- Secondary: pyicoshift.Icoshift 0.0.3 (`equivalent-on-domain`). For finite spectra with explicit consecutive windows and adjacent filling, use tail_mode=keep_last and lag_bounds=manual with matching integer lags. For whole-spectrum alignment use one interval, tail_mode=align and lag_bounds=half_interval. With one interval, keep_last copies the entire input.

Four translated Gaussian spectra with 64 channels, 16-channel intervals and max_shift=3. The qualified fixed-window domain requires a unique positive signed maximum that also uniquely maximizes magnitude in every row and interval.
Complete held-out array.

Exact on the translated peaks at elementwise atol 1e-12 + rtol 1e-10. Two Laplace campaign inputs and random-walk spectra are outside the domain and remain measured differences (7.0602623, 3.7053278 and 6.1843920 max absolute): GNU Octave returns the conjugate-symmetric correlation as a complex array and its max orders by magnitude. The stock output differs on exactly those row-intervals.
`benchmarks/cross_binding/tests/test_published_references_alignment.py:test_icoshift_matches_the_authors_code`


---

_See also_: [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)