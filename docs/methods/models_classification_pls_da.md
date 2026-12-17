# `pls_da` — n4m.estimators.classification.pls_da

_Namespace_: **`n4m.estimators.classification`** · _Fully-qualified_: `n4m.estimators.classification.pls_da` · _Catalog id_: `models.classification.pls_da`

## API surface

**C ABI:** no standalone exported symbol is declared for this method.

**Python (verified public re-export):** `from n4m.roles import PLSDA`

**Signature:** [`PLSDA(*, n_components = 2, scale_x = True, scale_y = True)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L3768)

**R (source-verified):** [`n4m_pls_da(n_components = 2L, scale_x = TRUE, scale_y = TRUE)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R).

```r
library(n4m)
result <- n4m_pls_da()
```

**MATLAB / Octave** · [Usage example](https://methods.nirs4all.org/methods/models_classification_pls_da.html#panel-matlab) · [Binding source](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/RolePipeline.m)

### Parameters

| Name | Type | Default |
|---|---|---|
| `n_components` | `—` | `2` |
| `scale_x` | `—` | `True` |
| `scale_y` | `—` | `True` |

## Explanations

### Bibliographic source

Barker, M. and Rayens, W. (2003). Partial least squares for discrimination. [DOI](https://doi.org/10.1002/cem.785).

### Mathematical principle

Fit regression on one indicator per class and predict the class with the highest response.

### Appropriate uses

Supervised classification of collinear spectra. Select the rank using validation rows.

### Limits and validation

Scores can exceed the unit interval. Class imbalance affects the indicator variances.

### Implementation

The classifier learns its sorted class list and NIPALS calibration from the training fold. The binary reference uses ropls 1.34.0 with one component and unit-variance scaling.

### Sources and provenance

https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/estimator/classifier_adapters.cpp; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/estimator.h

## Catalog note

Fit PLS-DA to one indicator column per sorted class and select the largest fitted response. Decisions are unbounded scores. Exact ties select the first class.


_See also_: [methods index](index.md).