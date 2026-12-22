# `pp_simple_scale` — Column-wise min–max scaling to [0, 1]

_Group_: **Preprocessing** · _C ABI_: `n4m_transform_simple_scale_*`

## Description

Column-wise scaling to ``[0, 1]`` over the training rows.

## Parameters

_No constructor parameters._

## API and bindings

**C ABI (ABI 2):** [`n4m_transform_simple_scale_create`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/scaling.h#L28) · [`n4m_transform_simple_scale_destroy`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/scaling.h#L30) · [`n4m_transform_simple_scale_transform`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/scaling.h#L32). Use the linked public header for the exact signature, configuration, and result handles.

**Python (verified public re-export):**

```python
from n4m.transform.scaling import SimpleScale
```

Source signature: [`SimpleScale()`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/_impl/preprocessing.py#L202).

**R** · [Usage example](https://methods.nirs4all.org/methods/pp_simple_scale.html#panel-r) · [Binding source](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L1671)

**MATLAB / Octave** · [Usage example](https://methods.nirs4all.org/methods/pp_simple_scale.html#panel-matlab) · [Binding source](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/RolePipeline.m)

## Explanations

### Bibliographic source

No canonical paper: this is the affine min–max transform $(x_j-\min x_j)/(\max x_j-\min x_j)$.

### Mathematical principle

For each column, the operation computes its minimum and maximum over the supplied rows and scales their differences from the minimum by the reciprocal range. Ranges below ten times binary64 machine epsilon use a unit denominator, as in scikit-learn 1.9.1 MinMaxScaler.

### Appropriate uses

Putting wavelength variables on a common bounded numeric scale before distance- or regularization-sensitive procedures.

### Limits and validation

Extrema are sensitive to outliers. The stateless C ABI and Python callable recompute them for every input and map constant columns to zero. The generic estimator and Python `n4m.roles.SimpleScale` retain the calibration extrema. On a constant calibration column they subtract the calibration minimum from held-out values. Held-out values can fall outside [0, 1].

### Implementation

`n4m.transform.scaling.SimpleScale` uses `n4m_transform_simple_scale_*`; column extrema and affine scaling are in `preprocessing/scaling/simple_scale.c`.

The ABI-2 implementation is the `n4m_transform_simple_scale_*` lifecycle in libn4m.

### Sources and provenance

https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/preprocessing/scaling/simple_scale.c


---

_See also_: [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)