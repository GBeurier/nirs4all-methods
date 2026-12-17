# `exponential_pls` — n4m.estimators.regression.online.exponential_pls

_Namespace_: **`n4m.estimators.regression.online`** · _Fully-qualified_: `n4m.estimators.regression.online.exponential_pls` · _Catalog id_: `models.specialized.exponential_pls`

## API surface

**C ABI:** no standalone exported symbol is declared for this method.

**Python (verified public re-export):** `from n4m.roles import ExponentialPLS`

**Signature:** [`ExponentialPLS(*, n_components = 2, forgetting_factor = 1, scale_x = True, scale_y = True)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L5027)

**R (source-verified):** [`n4m_exponential_pls(n_components = 2L, forgetting_factor = 1.0, scale_x = TRUE, scale_y = TRUE)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R).

```r
library(n4m)
result <- n4m_exponential_pls()
```

**MATLAB / Octave** · [Usage example](https://methods.nirs4all.org/methods/models_specialized_exponential_pls.html#panel-matlab) · [Binding source](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/RolePipeline.m)

### Parameters

| Name | Type | Default |
|---|---|---|
| `n_components` | `—` | `2` |
| `forgetting_factor` | `—` | `1` |
| `scale_x` | `—` | `True` |
| `scale_y` | `—` | `True` |

## Explanations

### Bibliographic source

Dayal and MacGregor (1997). Recursive exponentially weighted PLS and its applications to adaptive control and prediction. [DOI](https://doi.org/10.1016/S0959-1524(97)80001-7).

### Mathematical principle

Discount the previous centered predictor and predictor-response cross-products before adding the new row. Extract the final regression from those moments by improved kernel PLS.

### Appropriate uses

Adapt a calibration to gradual process drift when observations arrive in chronological order.

### Limits and validation

Every fit begins a new stream. The final predictor retains no continuation state. A factor near zero can leave too few informative rows for the requested rank.

### Implementation

Each update uses a rank-one correction to the discounted cross-products. The independent weighted IKPLS comparison reconstructs every row weight explicitly.

### Sources and provenance

https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/model.cpp; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/estimator.h

## Catalog note

Chronological exponentially weighted PLS. Updates centered moments per row. The exported N4MM model retains the final calibration and transforms. Each fit starts a new stream.


_See also_: [methods index](index.md).