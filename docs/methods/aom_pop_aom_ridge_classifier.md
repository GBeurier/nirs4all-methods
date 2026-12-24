# `aom_ridge_classifier` — n4m.model_selection.aom_search.aom_ridge_classifier

_Namespace_: **`n4m.model_selection.aom_search`** · _Fully-qualified_: `n4m.model_selection.aom_search.aom_ridge_classifier` · _Catalog id_: `aom_pop.aom_ridge_classifier`

## API surface

**C ABI:** no standalone exported symbol is declared for this method.

**Python (verified public re-export):** `from n4m.roles import AOMRidgeClassifier`

**Signature:** [`AOMRidgeClassifier(*, op_kinds = (0, 8, 8, 9, 9, 9, 7, 7, 15), param_offsets = (0, 0, 2, 4, 7, 10, 13, 14, 15, 16), op_params = (11, 2, 21, 3, 11, 2, 1, 21, 3, 1, 11, 2, 2, 1, 2, 1), alpha_grid_low = -6, alpha_grid_high = 6, alpha_grid_size = 50, cv = 5, C = 1, max_iter = 500)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L580)

**R (source-verified):** [`n4m_aom_ridge_classifier(op_kinds = c(0L, 8L, 8L, 9L, 9L, 9L, 7L, 7L, 15L), param_offsets = c(0L, 0L, 2L, 4L, 7L, 10L, 13L, 14L, 15L, 16L), op_params = c(11.0, 2.0, 21.0, 3.0, 11.0, 2.0, 1.0, 21.0, 3.0, 1.0, 11.0, 2.0, 2.0, 1.0, 2.0, 1.0), alpha_grid_low = -6.0, alpha_grid_high = 6.0, alpha_grid_size = 50L, cv = 5L, C = 1.0, max_iter = 500L)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R).

```r
library(n4m)
result <- n4m_aom_ridge_classifier()
```

**MATLAB / Octave** · [Usage example](https://methods.nirs4all.org/methods/aom_pop_aom_ridge_classifier.html#panel-matlab) · [Binding source](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/RolePipeline.m)

### Parameters

| Name | Type | Default |
|---|---|---|
| `op_kinds` | `—` | `(0, 8, 8, 9, 9, 9, 7, 7, 15)` |
| `param_offsets` | `—` | `(0, 0, 2, 4, 7, 10, 13, 14, 15, 16)` |
| `op_params` | `—` | `(11, 2, 21, 3, 11, 2, 1, 21, 3, 1, 11, 2, 2, 1, 2, 1)` |
| `alpha_grid_low` | `—` | `-6` |
| `alpha_grid_high` | `—` | `6` |
| `alpha_grid_size` | `—` | `50` |
| `cv` | `—` | `5` |
| `C` | `—` | `1` |
| `max_iter` | `—` | `500` |

## Explanations

### Bibliographic source

Beurier, G. et al. (2026). Reframing preprocessing selection as model-internal calibration in near-infrared spectroscopy. [arXiv](https://arxiv.org/abs/2605.13587). Ridge: Hoerl, A. and Kennard, R. (1970). [DOI](https://doi.org/10.1080/00401706.1970.10488634). Held-out outputs for the logistic head: Platt, J. (1999). Probabilistic outputs for support vector machines and comparisons to regularized likelihood methods.

### Mathematical principle

Fit one ridge on the scaled outputs of all strict-linear operators for balanced class columns, then a class-weighted logistic regression on the standardized held-out ridge outputs.

### Appropriate uses

Classification of spectra when no single preprocessing is expected to be enough.

### Limits and validation

The selection needs an outer assessment. Every class needs rows in two folds at least, and few rows for each class give a weak head.

### Implementation

The state is one affine model from the spectra to the log odds. The reference enumerates every penalty and fold with NumPy and scikit-learn 1.9.1.

### Sources and provenance

https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/estimator/classifier_adapters.cpp; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/aom_superblock.cpp; https://github.com/GBeurier/nirs4all-methods/blob/main/parity/aom_ridge_classifier_reference.py

## Qualification

The primary reference uses NumPy operators, scikit-learn Ridge for every penalty and fold, scikit-learn LogisticRegression (composed stock primitives).
Operators as NumPy matrices, the lowest mean fold error of the balanced class columns, then the balanced logistic regression on the standardized held-out ridge outputs.

## Catalog note

Fit one ridge on the outputs of all strict-linear operators, each scaled to unit mean square, for balanced class columns. The penalty has the lowest mean fold RMSE. A balanced logistic regression on the standardized held-out ridge outputs gives the probabilities.


_See also_: [methods index](index.md).