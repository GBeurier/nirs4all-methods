# `dynamic_pls` — n4m.estimators.regression.latent.dynamic_pls

_Namespace_: **`n4m.estimators.regression.latent`** · _Fully-qualified_: `n4m.estimators.regression.latent.dynamic_pls` · _Catalog id_: `models.pls.dynamic_pls`

## API surface

**C ABI:** no standalone exported symbol is declared for this method.

**Python (verified public re-export):** `from n4m.roles import DynamicPLS`

**Signature:** [`DynamicPLS(*, n_components = 2, lags = 1, scale = True, tol = 1e-12, max_iter = 1000)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L4386)

**R (source-verified):** [`n4m_dynamic_pls(n_components = 2L, lags = 1L, scale = TRUE, tol = 1e-12, max_iter = 1000L)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R).

```r
library(n4m)
result <- n4m_dynamic_pls()
```

**MATLAB / Octave** · [Usage example](https://methods.nirs4all.org/methods/models_pls_dynamic_pls.html#panel-matlab) · [Binding source](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/procedure.m)

### Parameters

| Name | Type | Default |
|---|---|---|
| `n_components` | `—` | `2` |
| `lags` | `—` | `1` |
| `scale` | `—` | `True` |
| `tol` | `—` | `1e-12` |
| `max_iter` | `—` | `1000` |

## Explanations

### Bibliographic source

Dong and Qin (2015). Dynamic-Inner Partial Least Squares for Dynamic Data Modeling. [Table 1](https://skoge.folk.ntnu.no/prost/proceedings/adchem2015/media/papers/0234.pdf).

### Mathematical principle

Learn one predictor direction and lag weights jointly, then regress each response score on the current and preceding predictor scores. Deflate the aligned response rows only.

### Appropriate uses

Use for equally spaced time series with delayed effects. Preserve chronological order.

### Limits and validation

One independent sequence per input block. The first lags query observations supply history and have no prediction. No past responses are used as predictors.

### Implementation

The compact SVD solves the inner regression. The procedure returns coefficients in current-to-past order, an intercept, held-out predictions and zero-based row indices.

### Sources and provenance

https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/model.cpp; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/estimator.h

## Catalog note

Input-only lagged inner regression. Returns predictions and row_indices for the target sequence starting at lags, plus coefficients and intercept. Rows before lags have no complete history.


_See also_: [methods index](index.md).