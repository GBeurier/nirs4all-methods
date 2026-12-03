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

**R:** no current source-verified entry point was found for this catalog method.

**MATLAB / Octave:** no current source-verified entry point was found for this catalog method.

## Explanations

### Bibliographic source

Vakayil & Joseph (2022), *Data Twinning*. The external reference is [R twinning::twin](https://cran.r-project.org/web/packages/twinning/refman/twinning.html) with the same starting row. The earlier support-points split was published separately as [SPlit](https://doi.org/10.1080/00401706.2021.1921037).

### Mathematical principle

Drop constant columns and z-score the rest. Let $r=\lfloor1/test\_size\rfloor$ and choose a seeded start. Repeatedly take the r nearest active samples to the current point, place the closest representative in the smaller twin (test), deactivate that neighborhood, and choose the next current point from the remaining set near the farthest deactivated member. Training is the ascending complement.

### Appropriate uses

Producing model-independent train/test twins intended to have similar multivariate distributions.

### Limits and validation

The Python names are `SPlitSplitter` and `DataTwinning`. The reciprocal conversion quantizes `test_size` through integer r. The seed determines the starting row. The R parity protocol covers distinct rows across several distributions and geometries, including a final partial group.

### Implementation

Python role API `n4m.model_selection.splitters.DataTwinning`; binding class `SPlitSplitter`; ABI 2 family `n4m_model_selection_data_twinning_{create,split,destroy}`.

The ABI-2 implementation is the `n4m_model_selection_data_twinning_*` lifecycle in libn4m.

### Sources and provenance

https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/splitters/split_splitter.h; https://doi.org/10.1080/00401706.2021.1921037


---

_See also_: [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)