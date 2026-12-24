# `local_ridge` — n4m.estimators.regression.local.local_ridge

_Namespace_: **`n4m.estimators.regression.local`** · _Fully-qualified_: `n4m.estimators.regression.local.local_ridge` · _Catalog id_: `models.local.local_ridge`

## API surface

**C ABI:** no standalone exported symbol is declared for this method.

**Python (verified public re-export):** `from n4m.roles import LocalRidge`

**Signature:** [`LocalRidge(*, k = 50, alpha = 1, local_weight_beta = 1)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L4172)

**R (source-verified):** [`n4m_local_ridge(k = 50L, alpha = 1.0, local_weight_beta = 1.0)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R).

```r
library(n4m)
result <- n4m_local_ridge()
```

**MATLAB / Octave** · [Usage example](https://methods.nirs4all.org/methods/models_local_local_ridge.html#panel-matlab) · [Binding source](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/procedure.m)

### Parameters

| Name | Type | Default |
|---|---|---|
| `k` | `—` | `50` |
| `alpha` | `—` | `1` |
| `local_weight_beta` | `—` | `1` |

## Explanations

### Bibliographic source

Beurier et al. (2026). [Operator-adaptive PLS and Ridge, supplements S7 and S11](https://arxiv.org/abs/2605.13587).

### Mathematical principle

Select the training rows nearest to each query in kernel distance, solve ridge on the corresponding training submatrix and optionally blend with global ridge. The largest inner products with the query do not identify the nearest rows.

### Appropriate uses

Compare locality on training-only partitions. The published local ablation can perform worse than global ridge. Keep an independent evaluation set.

### Limits and validation

Fix the training representation before querying. A distance tie favors the earlier training row.

### Implementation

A fixed candidate returns predictions and the effective neighbor count. The caller owns fold identities, branch training and selection across candidates.

### Sources and provenance

https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/aom_superblock.cpp; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/estimator.h

## Qualification

The primary reference uses numpy.argsort and numpy.linalg.solve on centered kernel submatrices (composed stock primitives).
Centered linear training and cross kernels with positive ridge penalty and the k nearest rows in kernel distance, without ties at rank k.

- Secondary: scikit-learn KernelRidge on a selected centered Gram matrix 1.9.1 (`equivalent-on-domain`). The k nearest rows in linear kernel distance, positive penalty, training-only means. NearestNeighbors chooses the rows.

## Catalog note

Fixed-candidate local or blended Ridge on a supplied training-fitted representation. The host selects branches, neighbor counts, penalties and blend coefficients by inner validation. The neighbors are the nearest rows. nirs4all-aom 0.10.4 took the largest inner products and is no longer a reference.


_See also_: [methods index](index.md).