# `kopls` — n4m.estimators.regression.latent.kopls

_Namespace_: **`n4m.estimators.regression.latent`** · _Fully-qualified_: `n4m.estimators.regression.latent.kopls` · _Catalog id_: `models.pls.kopls`

## API surface

**C ABI:** no standalone exported symbol is declared for this method.

**Python (verified public re-export):** `from n4m.roles import KOPLS`

**Signature:** [`KOPLS(*, n_components = 1, n_orthogonal = 1, kernel = 'rbf', gamma = 0, coef0 = 1, degree = 3, scale_y = False)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L4519)

**R (source-verified):** [`n4m_kopls(n_components = 1L, n_orthogonal = 1L, kernel = "rbf", gamma = 0.0, coef0 = 1.0, degree = 3L, scale_y = FALSE)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R).

```r
library(n4m)
result <- n4m_kopls()
```

**MATLAB / Octave** · [Usage example](https://methods.nirs4all.org/methods/models_pls_kopls.html#panel-matlab) · [Binding source](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/RolePipeline.m)

### Parameters

| Name | Type | Default |
|---|---|---|
| `n_components` | `—` | `1` |
| `n_orthogonal` | `—` | `1` |
| `kernel` | `—` | `'rbf'` |
| `gamma` | `—` | `0` |
| `coef0` | `—` | `1` |
| `degree` | `—` | `3` |
| `scale_y` | `—` | `False` |

## Explanations

### Bibliographic source

Rantalainen et al. (2007). Kernel-based orthogonal projections to latent structures. [DOI](https://doi.org/10.1002/cem.1071).

### Mathematical principle

Extract predictive scores from the response covariance in the centered kernel and project orthogonal scores out before the final least-squares regression.

### Appropriate uses

Separate predictive and orthogonal variation when predictors have nonlinear structure.

### Limits and validation

The training Gram matrix needs quadratic space. Fitted models retain the training predictors. Unresolved directions cause a numerical refusal.

### Implementation

The native implementation tracks each score as a dual vector and saves the combined regression map. A query only needs its kernel row against training predictors.

### Sources and provenance

https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/kernel_pls.cpp; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/estimator.h

## Catalog note

K-OPLS on a centered Gram matrix. Retains training rows for kernel evaluation. Predictive component count cannot exceed resolved response rank.


_See also_: [methods index](index.md).