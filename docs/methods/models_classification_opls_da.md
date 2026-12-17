# `opls_da` — n4m.estimators.classification.opls_da

_Namespace_: **`n4m.estimators.classification`** · _Fully-qualified_: `n4m.estimators.classification.opls_da` · _Catalog id_: `models.classification.opls_da`

## API surface

**C ABI:** no standalone exported symbol is declared for this method.

**Python (verified public re-export):** `from n4m.roles import OPLSDA`

**Signature:** [`OPLSDA(*, n_components = 2, pls_components = 1, scale_x = True, scale_y = True)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L3740)

**R (source-verified):** [`n4m_opls_da(n_components = 2L, pls_components = 1L, scale_x = TRUE, scale_y = TRUE)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R).

```r
library(n4m)
result <- n4m_opls_da()
```

**MATLAB / Octave** · [Usage example](https://methods.nirs4all.org/methods/models_classification_opls_da.html#panel-matlab) · [Binding source](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/RolePipeline.m)

### Parameters

| Name | Type | Default |
|---|---|---|
| `n_components` | `—` | `2` |
| `pls_components` | `—` | `1` |
| `scale_x` | `—` | `True` |
| `scale_y` | `—` | `True` |

## Explanations

### Bibliographic source

Bylesjö et al. (2006). OPLS discriminant analysis. [DOI](https://doi.org/10.1002/cem.1006).

### Mathematical principle

Filter variation orthogonal to the leading predictive direction before regressing class indicators.

### Appropriate uses

Separate within-class variation from a predictive spectral direction in binary classification.

### Limits and validation

For multiple classes the filter is relative to the leading direction. Scores are unbounded. The ropls reference covers one predictive and one orthogonal component on binary labels.

### Implementation

The fitted rotations project new spectra without new labels. The class with the largest response wins, with ties resolved in ascending class order.

### Sources and provenance

https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/estimator/classifier_adapters.cpp; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/estimator.h

## Catalog note

Fit OPLS-DA to one indicator column per sorted class and select the largest fitted response. Decisions are unbounded scores. Exact ties select the first class.


_See also_: [methods index](index.md).