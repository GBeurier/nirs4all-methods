# `pp_simple_scale` — Column-wise min–max scaling to [0, 1]

_Group_: **Preprocessing** · _C ABI_: `n4m_transform_simple_scale_*`

## Description

Column-wise min-max scaling to ``[0, 1]``.

## Parameters

_No constructor parameters._

## API and bindings

**C ABI (ABI 2):** [`n4m_transform_simple_scale_create`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/scaling.h#L26) · [`n4m_transform_simple_scale_destroy`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/scaling.h#L28) · [`n4m_transform_simple_scale_transform`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/scaling.h#L30). Use the linked public header for the exact signature, configuration, and result handles.

**Python (verified public re-export):**

```python
from n4m.transform.scaling import SimpleScale
```

Source signature: [`SimpleScale()`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/_impl/preprocessing.py#L186).

**R:** no current source-verified entry point was found for this catalog method.

**MATLAB / Octave:** no current source-verified entry point was found for this catalog method.

## Explanations

### Bibliographic source

No canonical paper: this is the affine min–max transform $(x_j-\min x_j)/(\max x_j-\min x_j)$.

### Mathematical principle

Each nonconstant column uses its observed minimum and maximum to map the
extrema to zero and one. A zero range uses a unit denominator. The stateless
operation maps a constant column to zero. The fitted estimator retains
calibration extrema, so a held-out value in a constant calibration column is
transformed by subtracting the calibration minimum. For any representable
nonzero range, the fitted and stateless routes use that range as the
denominator without a lower cutoff.

### Appropriate uses

Putting wavelength variables on a common bounded numeric scale before distance- or regularization-sensitive procedures.

### Limits and validation

Extrema are sensitive to outliers. The stateless C ABI and the
`n4m.transform.scaling.SimpleScale` callable recompute them on each input
matrix. The generic estimator and Python `n4m.roles.SimpleScale` fit and retain
the calibration extrema. Held-out values can fall outside [0, 1].

### Implementation

`n4m.transform.scaling.SimpleScale` uses `n4m_transform_simple_scale_*`; column extrema and affine scaling are in `preprocessing/scaling/simple_scale.c`.

The ABI-2 implementation is the `n4m_transform_simple_scale_*` lifecycle in libn4m.

### Sources and provenance

https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/preprocessing/scaling/simple_scale.c


---

_See also_: [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)