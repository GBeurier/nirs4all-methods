# `pp_norris_williams` — Norris–Williams segment-gap derivative

_Group_: **Preprocessing** · _C ABI_: `n4m_transform_norris_williams_*`

## Description

Segment smoothing and gap finite differences.

<details>
<summary>Full binding docstring</summary>

```text
Segment smoothing and gap finite differences.

``formulation`` selects the published variant, as in the native role.
```
</details>

## Parameters

| Name | Type | Default |
|------|------|---------|
| `segment` | `int` | `5` |
| `gap` | `int` | `5` |
| `derivative_order` | `int` | `1` |
| `delta` | `float` | `1.0` |
| `formulation` | `str` | `'centered_gap'` |

## API and bindings

**C ABI (ABI 2):** [`n4m_transform_norris_williams_create`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/smoothing.h#L127) · [`n4m_transform_norris_williams_destroy`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/smoothing.h#L130) · [`n4m_transform_norris_williams_transform`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/smoothing.h#L132). Use the linked public header for the exact signature, configuration, and result handles.

**Python (verified public re-export):**

```python
from n4m.transform.smoothing import NorrisWilliams
```

Source signature: [`NorrisWilliams(segment: int = 5, gap: int = 5, derivative_order: int = 1, delta: float = 1.0, formulation: str = 'centered_gap')`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/_impl/preprocessing.py#L470).

**R** · [Usage example](https://methods.nirs4all.org/methods/pp_norris_williams.html#panel-r) · [Binding source](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L1557)

**MATLAB / Octave** · [Usage example](https://methods.nirs4all.org/methods/pp_norris_williams.html#panel-matlab) · [Binding source](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/RolePipeline.m)

## Explanations

### Bibliographic source

Norris & Williams (1984), *Optimization of mathematical treatments of raw near-infrared signal in the measurement of protein in hard red spring wheat*, Cereal Chemistry 61, 158–165 (bibliographic record: https://www.cerealsgrains.org/publications/cc/backissues/1984/Documents/61_158.pdf).

### Mathematical principle

Each row is first averaged in non-overlapping or sliding segments of length `segment`; first or second finite differences are then taken between segment means separated by `gap`, scaled by `delta`. Smoothing precedes differentiation.

### Appropriate uses

Traditional NIR pretreatment for attenuating noise while removing offsets or linear background and sharpening broad bands.

### Limits and validation

Segment and gap are channel counts and assume a uniform grid. The output loses edge positions, large gaps blur narrow bands, and differentiation still amplifies residual noise.

### Implementation

`n4m.transform.smoothing.NorrisWilliams` uses `n4m_transform_norris_williams_*`; segment averaging and gap derivatives are in `preprocessing/derivatives/norris_williams.c`.

The ABI-2 implementation is the `n4m_transform_norris_williams_*` lifecycle in libn4m.

### Sources and provenance

https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/preprocessing/derivatives/norris_williams.c; https://www.cerealsgrains.org/publications/cc/backissues/1984/Documents/61_158.pdf

## Qualification

Primary reference: chemotools.derivative.NorrisWilliams c7a53094c3b4ec789e3e4985c5bea95870426298.
preset=chemotools, nearest edges: (segment, gap, derivative_order) = (3, 5, 1) and (5, 7, 2), on three widths each. Segment one is outside the measured chemotools domain. Physical spacing is a unit conversion after the dedicated stencil.

[Package source or manual](https://github.com/paucablop/chemotools/blob/c7a53094c3b4ec789e3e4985c5bea95870426298/chemotools/derivative/_norris_william.py)

preset=chemotools; segment=window_length; gap=gap_size; derivative_order=deriv; delta converts channel differences to physical units. 6/6 portable CLI cells within atol 1e-12 + rtol 1e-10. Maximum absolute 2.22045e-15 and relative 1.04551e-11.

- Secondary: prospectr::gapDer 0.2.8 (`equivalent-on-domain`). Trimmed finite differences of nonoverlapping boxcar averages, with matching odd gap and segment.
  9/9 portable CLI cells within atol 1e-12 + rtol 1e-10. Maximum absolute 1.77636e-15 and relative 2.39061e-12.

preset=chemotools, nearest edges: (segment, gap, derivative_order) = (3, 5, 1) and (5, 7, 2), on three widths each. Segment one is outside the measured chemotools domain. Physical spacing is a unit conversion after the dedicated stencil.
Full row width after nearest-edge convolution.

6/6 portable CLI cells within atol 1e-12 + rtol 1e-10. Maximum absolute 2.22045e-15 and relative 1.04551e-11.
`benchmarks/cross_binding/tests/test_s17a_published.py:test_published_profile`


---

_See also_: [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)