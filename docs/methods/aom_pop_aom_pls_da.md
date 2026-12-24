# `aom_pls_da` — n4m.model_selection.aom_search.aom_pls_da

_Namespace_: **`n4m.model_selection.aom_search`** · _Fully-qualified_: `n4m.model_selection.aom_search.aom_pls_da` · _Catalog id_: `aom_pop.aom_pls_da`

## API surface

**C ABI:** no standalone exported symbol is declared for this method.

**Python (verified public re-export):** `from n4m.roles import AOMPLSDA`

**Signature:** [`AOMPLSDA(*, selection = 'global', n_components = 0, max_components = 15, op_kinds = (0, 8, 8, 9, 9, 9, 7, 7, 15), param_offsets = (0, 0, 2, 4, 7, 10, 13, 14, 15, 16), op_params = (11, 2, 21, 3, 11, 2, 1, 21, 3, 1, 11, 2, 2, 1, 2, 1), cv = 5, C = 1, max_iter = 500)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L456)

**R (source-verified):** [`n4m_aom_pls_da(selection = "global", n_components = 0L, max_components = 15L, op_kinds = c(0L, 8L, 8L, 9L, 9L, 9L, 7L, 7L, 15L), param_offsets = c(0L, 0L, 2L, 4L, 7L, 10L, 13L, 14L, 15L, 16L), op_params = c(11.0, 2.0, 21.0, 3.0, 11.0, 2.0, 1.0, 21.0, 3.0, 1.0, 11.0, 2.0, 2.0, 1.0, 2.0, 1.0), cv = 5L, C = 1.0, max_iter = 500L)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R).

```r
library(n4m)
result <- n4m_aom_pls_da()
```

**MATLAB / Octave** · [Usage example](https://methods.nirs4all.org/methods/aom_pop_aom_pls_da.html#panel-matlab) · [Binding source](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/RolePipeline.m)

### Parameters

| Name | Type | Default |
|---|---|---|
| `selection` | `—` | `'global'` |
| `n_components` | `—` | `0` |
| `max_components` | `—` | `15` |
| `op_kinds` | `—` | `(0, 8, 8, 9, 9, 9, 7, 7, 15)` |
| `param_offsets` | `—` | `(0, 0, 2, 4, 7, 10, 13, 14, 15, 16)` |
| `op_params` | `—` | `(11, 2, 21, 3, 11, 2, 1, 21, 3, 1, 11, 2, 2, 1, 2, 1)` |
| `cv` | `—` | `5` |
| `C` | `—` | `1` |
| `max_iter` | `—` | `500` |

## Explanations

### Bibliographic source

Beurier, G. et al. (2026). Reframing preprocessing selection as model-internal calibration in near-infrared spectroscopy. [arXiv](https://arxiv.org/abs/2605.13587). The paper reports the method but does not define its encoding, its selection criterion or its logistic head. PLS-DA: Barker, M. and Rayens, W. (2003). [DOI](https://doi.org/10.1002/cem.785).

### Mathematical principle

Choose strict-linear operators and the PLS component count by the fold error on balanced class columns, then fit a class-weighted logistic regression on the standardized scores.

### Appropriate uses

Classification of spectra when the best preprocessing is not known.

### Limits and validation

The selection needs an outer assessment. Large classes keep more weight in the PLS directions.

### Implementation

The state is one affine model from the spectra to the log odds. The reference enumerates every operator, component count and fold with NumPy, R pls 2.8.5 and scikit-learn 1.9.1.

### Sources and provenance

https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/estimator/classifier_adapters.cpp; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/aom_selection.cpp; https://github.com/GBeurier/nirs4all-methods/blob/main/parity/aom_pls_da_reference.py

## Qualification

The primary reference uses NumPy operators, R pls::simpls.fit for every operator and fold, scikit-learn LogisticRegression (composed stock primitives).
Operators as NumPy matrices, the lowest mean fold error of the balanced class columns, then the balanced logistic regression on standardized scores. Selection per component with one operator.

## Catalog note

Select strict-linear operators and the component count of a PLS on balanced class columns by the fold RMSE, then fit a balanced logistic regression on the standardized scores. The spectra are centred and never scaled.


_See also_: [methods index](index.md).