# `pp_dtw_align` — Dynamic time warping spectral alignment

_Group_: **Signal transforms** · _C ABI_: `n4m_transform_dtw_align_*`

## Description

Dynamic-time-warping alignment to a fixed-length reference.

## Parameters

| Name | Type | Default |
|------|------|---------|
| `reference` | `—` | `None` |

## API and bindings

**C ABI (ABI 2):** [`n4m_transform_dtw_align_create`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/alignment.h#L38) · [`n4m_transform_dtw_align_destroy`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/alignment.h#L41) · [`n4m_transform_dtw_align_fit`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/alignment.h#L42) · [`n4m_transform_dtw_align_is_fitted`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/alignment.h#L47) · [`n4m_transform_dtw_align_transform`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/alignment.h#L44). Use the linked public header for the exact signature, configuration, and result handles.

**Python (verified public re-export):**

```python
from n4m.transform.alignment import DynamicTimeWarpingAlignment
```

Source signature: [`DynamicTimeWarpingAlignment(reference = None)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/_impl/advanced.py#L427).

**R:** no current source-verified entry point was found for this catalog method.

**MATLAB / Octave:** no current source-verified entry point was found for this catalog method.

## Explanations

### Bibliographic source

Sakoe & Chiba (1978), *Dynamic programming algorithm optimization for spoken word recognition*, IEEE Transactions on Acoustics, Speech, and Signal Processing 26(1), 43–49, https://doi.org/10.1109/TASSP.1978.1163055. The R implementation used as reference is described in Giorgino (2009), *Computing and Visualizing Dynamic Time Warping Alignments in R: The dtw Package*, Journal of Statistical Software 31(7), https://doi.org/10.18637/jss.v031.i07.

### Mathematical principle

With reference $r$ and a row $x$ of the same length, the cumulative cost is $D(i,j)=|r_i-x_j|+\min(D(i-1,j),D(i,j-1),D(i-1,j-1))$ over the full grid, with unit step weights and no band constraint (the `symmetric1` step pattern of the R dtw package). The warping path is traced back from the last cell, preferring the diagonal step on ties, then the reference step, then the row step. Each reference index receives the mean of the row values the path maps to it, so the output has the reference's length.

### Appropriate uses

Aligning spectra with nonlinear local wavelength shifts that cannot be represented by one global offset.

### Limits and validation

Unconstrained DTW can align unrelated bands and is quadratic in spectrum length. Amplitude differences affect the path, and the result depends on the reference. The reference and the rows must have the same number of channels. Exact ties between equal-cost paths are resolved by the order above; the comparison with R dtw uses real-valued random and smooth spectra without such ties.

### Implementation

`n4m.transform.alignment.DynamicTimeWarpingAlignment` wraps `n4m_transform_dtw_align_*`; the native path computation is in `cpp/src/c_api/c_api_advanced.cpp`. Primary reference: R `dtw::dtw` (dtw 1.23-3, T. Giorgino, established package) with `step.pattern = symmetric1` and absolute-difference cost, each reference index taking the mean of the row values its warping path maps to it: max abs difference 2.2e-16 on random rows of 5, 6 and 30 channels and on smooth shifted spectra. Secondary reference: NumPy exhaustive monotone paths on small widths (the former primary), `equivalent`. Parity tests: `benchmarks/cross_binding/tests/test_published_references_alignment.py::test_dtw_matches_r_dtw_with_unit_steps` and `bindings/python/tests/test_catalog_preprocessing_references.py::test_dtw_exhaustive_absolute_distance`.

The ABI-2 implementation is the `n4m_transform_dtw_align_*` lifecycle in libn4m.

### Sources and provenance

https://doi.org/10.1109/TASSP.1978.1163055; https://doi.org/10.18637/jss.v031.i07; https://CRAN.R-project.org/package=dtw; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/c_api/c_api_advanced.cpp


---

_See also_: [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)