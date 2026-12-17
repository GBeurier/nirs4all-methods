# `split_split_splitter` — Sequential data-twinning split

_Group_: **Splitters** · _C ABI_: `n4m_model_selection_data_twinning_*`

## Description

SPlit data-twinning splitter.

## Parameters

| Name | Type | Default |
|------|------|---------|
| `test_size` | `float` | `0.25` |
| `seed` | `int` | `0` |

## API and bindings

**C ABI (ABI 2):** [`n4m_model_selection_data_twinning_create`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/model_selection.h#L172) · [`n4m_model_selection_data_twinning_destroy`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/model_selection.h#L174) · [`n4m_model_selection_data_twinning_split`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/model_selection.h#L175). Use the linked public header for the exact signature, configuration, and result handles.

**Python (verified public re-export):**

```python
from n4m.model_selection.splitters import DataTwinning
```

Source signature: [`DataTwinning(test_size: float = 0.25, seed: int = 0)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/_impl/splitters.py#L447).

**R** · [Usage example](https://methods.nirs4all.org/methods/split_split_splitter.html#panel-r) · [Binding source](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L2071)

**MATLAB / Octave** · [Usage example](https://methods.nirs4all.org/methods/split_split_splitter.html#panel-matlab) · [Binding source](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/procedure.m)

## Explanations

### Bibliographic source

Vakayil, A. & Joseph, V. R. (2022). *Data Twinning*. Statistical Analysis and Data Mining 15(5), 598–610. https://doi.org/10.1002/sam.11574. The external reference is [R twinning::twin](https://cran.r-project.org/web/packages/twinning/refman/twinning.html) with the same starting row. The earlier support-points split was published separately as [SPlit](https://doi.org/10.1080/00401706.2021.1921037).

### Mathematical principle

Drop constant columns and z-score the rest. Set the test count to `ceil(test_size * n)` and choose a seeded start. Repeatedly take the nearest active samples to the current point, place the closest representative in the smaller twin (test), deactivate that neighborhood, and choose the next current point from the remaining set near the farthest deactivated member. Training is the ascending complement.

### Appropriate uses

Producing model-independent train/test twins intended to have similar multivariate distributions.

### Limits and validation

The Python names are `SPlitSplitter` and `DataTwinning`. The test twin needs at least two rows and at most `ceil(n / 2)`. The grouping schedule follows R twinning at compatible sizes and balances group sizes for other valid test counts.

### Implementation

Python role API `n4m.model_selection.splitters.DataTwinning`; binding class `SPlitSplitter`; ABI 2 family `n4m_model_selection_data_twinning_{create,split,destroy}`.

The ABI-2 implementation is the `n4m_model_selection_data_twinning_*` lifecycle in libn4m.

### Sources and provenance

https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/splitters/split_splitter.h; https://doi.org/10.1080/00401706.2021.1921037

## Qualification

Primary reference: twinning::twin 1.1.
At least one varying column and no ambiguous distance ties, with test count ceil(n/r) for the corresponding integer r.

- Secondary: twinning::twin (integer ratio control) 1.1 (`known-divergence`). When no integer inverse ratio yields the requested holdout count, the archive control records the stock call at the chosen integer ratio and the native call at its original fraction.

atol 1e-12 + rtol 1e-10 elementwise; row indices compare exactly.
`benchmarks/cross_binding/tests/test_stochastic_splitter_references.py:test_r_twinning_draws`


---

_See also_: [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)