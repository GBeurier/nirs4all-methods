# `pp_snip` — Statistics-sensitive nonlinear iterative peak clipping (SNIP)

_Group_: **Baseline correction** · _C ABI_: `n4m_transform_snip_*`

## Description

Statistics-sensitive nonlinear iterative peak-clipping baseline.

## Parameters

| Name | Type | Default |
|------|------|---------|
| `max_half_window` | `int` | `20` |

## API and bindings

**C ABI (ABI 2):** [`n4m_transform_snip_create`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/baseline.h#L138) · [`n4m_transform_snip_destroy`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/baseline.h#L140) · [`n4m_transform_snip_transform`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/baseline.h#L141). Use the linked public header for the exact signature, configuration, and result handles.

**Python (verified public re-export):**

```python
from n4m.transform.baseline import SNIP
```

Source signature: [`SNIP(max_half_window: int = 20)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/_impl/baseline.py#L215).

**R** · [Usage example](https://methods.nirs4all.org/methods/pp_snip.html#panel-r) · [Binding source](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L1531)

**MATLAB / Octave** · [Usage example](https://methods.nirs4all.org/methods/pp_snip.html#panel-matlab) · [Binding source](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/RolePipeline.m)

## Explanations

### Bibliographic source

Ryan, Clayton, Griffin, Sie & Cousens (1988), *SNIP, a statistics-sensitive background treatment for the quantitative analysis of PIXE spectra in geoscience applications*, Nuclear Instruments and Methods in Physics Research B 34(3), 396–402, https://doi.org/10.1016/0168-583X(88)90063-8.

### Mathematical principle

Starting from the spectrum extended by $m=$`max_half_window` linearly extrapolated points at both ends, for $w=1,\dots,m$ every point is replaced by $\min(b_i,(b_{i-w}+b_{i+w})/2)$ for the whole slice, so peaks narrower than the window are clipped downward. The baseline is the unpadded result and is subtracted from the original spectrum. No variance-stabilising transform is applied; the optional log-log-square transform of the data is a pre-step the caller applies.

### Appropriate uses

Background removal for spectra dominated by positive peaks with a characteristic maximum peak width.

### Limits and validation

`max_half_window` sets which structures are treated as peaks; broad bands can be removed and boundaries rely on the linear extrapolation. Published SNIP variants differ in transform and window order; this is the second-order (`filter_order=2`) clipping on raw data.

### Implementation

`n4m.transform.baseline.SNIP` uses `n4m_transform_snip_*`; the clipping schedule and edge extrapolation are in `preprocessing/baselines/snip.c`. Primary reference: Python `pybaselines.Baseline.snip` (pybaselines 1.2.1, D. Erb, established package; Ryan et al. clipping as adapted by Morháč et al. (1997, 2008, 2009) according to its documentation) with `filter_order=2`, `decreasing=False` and no smoothing, `max_half_window` mapped one-to-one; R baseline has no SNIP. Max abs difference at most 3.1e-15 for `max_half_window` 3 and 8 on the three campaign scenarios, inside the budget (atol 1e-12 + rtol 1e-10). Parity test: `benchmarks/cross_binding/tests/test_published_references_baselines.py::test_baselines_match_pybaselines_within_the_budget`.

The ABI-2 implementation is the `n4m_transform_snip_*` lifecycle in libn4m.

### Sources and provenance

https://doi.org/10.1016/0168-583X(88)90063-8; https://pypi.org/project/pybaselines/; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/preprocessing/baselines/snip.c


---

_See also_: [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)