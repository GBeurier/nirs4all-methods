# `aug_spline_smooth` — FITPACK cubic smoothing

_Group_: **Augmentation** · _C ABI_: `n4m_augmentation_spline_smoothing_*`

## Description

Spline smoothing augmenter.

## Parameters

| Name | Type | Default |
|------|------|---------|
| `rng` | `Optional[PCG64]` | `None` |
| `seed` | `int` | `0` |

## API and bindings

**C ABI (ABI 2):** [`n4m_augmentation_spline_smoothing_apply`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/augmentation/splines.h#L17) · [`n4m_augmentation_spline_smoothing_create`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/augmentation/splines.h#L14) · [`n4m_augmentation_spline_smoothing_destroy`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/augmentation/splines.h#L20). Use the linked public header for the exact signature, configuration, and result handles.

**Python (verified public re-export):**

```python
from n4m.augmentation.splines import SplineSmoothingAugmenter
```

Source signature: [`SplineSmoothingAugmenter(rng: Optional[PCG64] = None, seed: int = 0)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/_impl/augmentation.py#L1118).

**R** · [Usage example](https://methods.nirs4all.org/methods/aug_spline_smooth.html#panel-r) · [Binding source](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L871)

**MATLAB / Octave** · [Usage example](https://methods.nirs4all.org/methods/aug_spline_smooth.html#panel-matlab) · [Binding source](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/procedure.m)

## Explanations

### Bibliographic source

Reinsch (1967), *Smoothing by spline functions*, Numerische Mathematik 10, 177–183, DOI 10.1007/BF02162161 (https://doi.org/10.1007/BF02162161), provides the classical smoothing-spline basis; the exact fixed smoothing choice here is implementation-specific.

### Mathematical principle

Fit a cubic smoothing spline independently to each row on the channel grid and evaluate it on that same grid, following `scipy.interpolate.UnivariateSpline(x, y, k=3, s=1/p)` for $p$ channels: FITPACK `curfit` knot selection and smoothing followed by `splev`. The RNG and `seed` are accepted by the common wrapper but unused.

### Appropriate uses

Creating a smoothed view of spectra to reduce high-frequency variation during training.

### Limits and validation

This operator is deterministic and therefore does not enlarge a dataset with multiple draws. A fixed $1/p$ smoothing choice may be inappropriate across data scales. On the 3 × 32 augmentation test fixture, SciPy 1.17.1 and n4m agree. SciPy 1.18.1 chooses different knots on the same input and differs by up to 0.1305. Both fits meet the solver's tolerance around the requested residual sum of squares. SciPy 1.18 ported FITPACK to C. [Test fixture](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/tests/test_catalog_augmentation_references.py) · [SciPy release notes](https://docs.scipy.org/doc/scipy/release/1.18.0-notes.html)

### Implementation

Python role API `n4m.augmentation.splines.SplineSmoothingAugmenter`; ABI 2 family `n4m_augmentation_spline_smoothing_{create,apply,destroy}`.

The ABI-2 implementation is the `n4m_augmentation_spline_smoothing_*` lifecycle in libn4m.

### Sources and provenance

https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/augmentation/splines/spline_smoothing.h; https://doi.org/10.1007/BF02162161

## Qualification

Primary reference: SciPy UnivariateSpline 1.17.1.
Finite spectra with at least four channels.

atol 1e-12 + rtol 1e-10 elementwise; row indices compare exactly.
`benchmarks/cross_binding/tests/test_stochastic_augmentation_references.py:test_scipy_spline_smoothing`


---

_See also_: [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)