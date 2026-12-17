# `pp_range_disc` — Fixed-edge range discretization

_Group_: **Preprocessing** · _C ABI_: `n4m_transform_range_discretizer_*`

## Description

Integer binning against monotonic numeric edges.

## Parameters

| Name | Type | Default |
|------|------|---------|
| `edges` | `Sequence[float] \| None` | `None` |
| `edges_csv` | `str \| None` | `None` |

## API and bindings

**C ABI (ABI 2):** [`n4m_transform_range_discretizer_create`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/resampling.h#L71) · [`n4m_transform_range_discretizer_destroy`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/resampling.h#L74) · [`n4m_transform_range_discretizer_transform`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/resampling.h#L75). Use the linked public header for the exact signature, configuration, and result handles.

**Python (verified public re-export):**

```python
from n4m.transform.resampling import RangeDiscretizer
```

Source signature: [`RangeDiscretizer(edges: Sequence[float] | None = None, edges_csv: str | None = None)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/_impl/resampling.py#L218).

**R** · [Usage example](https://methods.nirs4all.org/methods/pp_range_disc.html#panel-r) · [Binding source](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L1615)

**MATLAB / Octave** · [Usage example](https://methods.nirs4all.org/methods/pp_range_disc.html#panel-matlab) · [Binding source](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/RolePipeline.m)

## Explanations

### Bibliographic source

No canonical paper: this is scalar quantization against user-supplied ordered edges, equivalent in concept to `numpy.digitize`: https://numpy.org/doc/stable/reference/generated/numpy.digitize.html.

### Mathematical principle

Every value is replaced by the integer index of the interval delimited by the stored monotonic numeric edges. Unlike k-bin discretization, no distribution statistics are learned from $X$.

### Appropriate uses

Applying domain-defined concentration or intensity bands consistently across datasets.

### Limits and validation

Discretization loses continuous information and results depend on edge inclusion semantics. The same edges are applied to all columns and may be unsuitable for wavelengths with different scales.

### Implementation

`n4m.transform.resampling.RangeDiscretizer` wraps `n4m_transform_range_discretizer_*`; edge validation and bin lookup are in `resampling/range_discretizer.c`.

The ABI-2 implementation is the `n4m_transform_range_discretizer_*` lifecycle in libn4m.

### Sources and provenance

https://numpy.org/doc/stable/reference/generated/numpy.digitize.html; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/preprocessing/resampling/range_discretizer.c

## Qualification

Primary reference: numpy.digitize 1.26.4.
Exact edges and adjacent representable values on three fixture widths.

[Package source or manual](https://numpy.org/doc/1.26/reference/generated/numpy.digitize.html)

Pass declared increasing edges with right=False. 9/9 portable CLI cells within atol 1e-12 + rtol 1e-10. Maximum absolute 0 and relative 0.

Exact edges and adjacent representable values on three fixture widths.
Entire output matrix.

9/9 portable CLI cells within atol 1e-12 + rtol 1e-10. Maximum absolute 0 and relative 0.
`benchmarks/cross_binding/tests/test_s17a_published.py:test_published_profile`


---

_See also_: [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)