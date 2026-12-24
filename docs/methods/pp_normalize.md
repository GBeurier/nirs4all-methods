# `pp_normalize` — Column-wise normalization

_Group_: **Preprocessing** · _C ABI_: `n4m_transform_normalize_*`

## Description

Column-wise normalisation with the statistics of the training rows.

## Parameters

| Name | Type | Default |
|------|------|---------|
| `feature_min` | `float` | `-1.0` |
| `feature_max` | `float` | `1.0` |

## API and bindings

**C ABI (ABI 2):** [`n4m_transform_normalize_create`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/scaling.h#L15) · [`n4m_transform_normalize_destroy`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/scaling.h#L18) · [`n4m_transform_normalize_transform`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/scaling.h#L19). Use the linked public header for the exact signature, configuration, and result handles.

**Python (verified public re-export):**

```python
from n4m.transform.scaling import Normalize
```

Source signature: [`Normalize(feature_min: float = -1.0, feature_max: float = 1.0)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/_impl/preprocessing.py#L184).

**R** · [Usage example](https://methods.nirs4all.org/methods/pp_normalize.html#panel-r) · [Binding source](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L1675)

**MATLAB / Octave** · [Usage example](https://methods.nirs4all.org/methods/pp_normalize.html#panel-matlab) · [Binding source](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/RolePipeline.m)

## Explanations

### Bibliographic source

No canonical paper: the default is column L2 normalization; a non-default feature range selects column-wise min–max scaling. The source defines this mode switch.

### Mathematical principle

With the default range `(-1, 1)`, every column is divided by $\sqrt{\sum_i X_{ij}^2}$. If either range endpoint is changed, each column is instead mapped affinely from its observed minimum and maximum to the requested interval.

### Appropriate uses

Equalizing feature magnitudes before algorithms sensitive to Euclidean scale, or mapping every wavelength to a prescribed numeric range.

### Limits and validation

The transformer role retains calibration statistics. The stateless ABI computes statistics per batch. A denominator below ten times binary64 machine epsilon becomes one. Zero columns stay zero in L2 mode. Constant columns map to the lower bound on calibration in range mode. The primary references are scikit-learn 1.9.1 normalize(axis=0) and MinMaxScaler, respectively.

### Implementation

`n4m.transform.scaling.Normalize` wraps `n4m_transform_normalize_*`; the exact default-mode branch is in `preprocessing/scaling/normalize.c`.

The ABI-2 implementation is the `n4m_transform_normalize_*` lifecycle in libn4m.

### Sources and provenance

https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/preprocessing/scaling/normalize.c

## Qualification

Primary reference: sklearn.preprocessing.MinMaxScaler (fitted range) 1.9.1.
Explicit non-default bounds selecting fitted range scaling, clip=False. Default (-1, 1) selects native fitted column L2.

[Package source or manual](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.MinMaxScaler.html)

MinMaxScaler owns fit and held-out transform. The default fitted column-L2 mode uses a native witness.

- Secondary: Octave norm 10.3.0 (`equivalent-on-domain`). Normalize each nonzero channel by its calibration Euclidean norm.

- Secondary: base::norm 4.3.3 (`equivalent-on-domain`). Normalize each nonzero channel by its calibration Euclidean norm.

- Secondary: ml-matrix Matrix.norm 6.15.1 (`equivalent-on-domain`). Normalize each nonzero channel by its calibration Euclidean norm.

- Secondary: numpy linalg.norm 2.4.6 (`equivalent-on-domain`). Normalize each nonzero channel by its calibration Euclidean norm.

Three ranges with a constant training column and held-out rows outside the fitted ranges.
Complete held-out array.

Elementwise atol 1e-12 + rtol 1e-10. Three of three pass; maximum absolute 2.77556e-16. The maximum relative error is 1 on a stock value 2.77556e-16 from zero.
`benchmarks/cross_binding/tests/test_s20b_published.py:test_normalize_range`

Nonzero and all-zero fit-time columns with distinct held-out row norms.
Exact held-out transform using the fit-time divisors.

Exact comparison or explicit floating-point tolerance in the witness.
`bindings/python/tests/test_s20b_analytic_witnesses.py:test_fitted_column_l2_keeps_training_divisors`


---

_See also_: [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)