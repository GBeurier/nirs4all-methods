# `pp_flex_svd` — Flexible truncated singular-value decomposition

_Group_: **Feature extraction** · _C ABI_: `n4m_decomposition_flexible_svd_*`

## Description

SVD with integer component selection.

## Parameters

| Name | Type | Default |
|------|------|---------|
| `n_components` | `float` | `5.0` |

## API and bindings

**C ABI (ABI 2):** [`n4m_decomposition_flexible_svd_create`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/decomposition.h#L52) · [`n4m_decomposition_flexible_svd_destroy`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/decomposition.h#L54) · [`n4m_decomposition_flexible_svd_fit`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/decomposition.h#L55) · [`n4m_decomposition_flexible_svd_is_fitted`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/decomposition.h#L60) · [`n4m_decomposition_flexible_svd_output_cols`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/decomposition.h#L62) · [`n4m_decomposition_flexible_svd_transform`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/decomposition.h#L57). Use the linked public header for the exact signature, configuration, and result handles.

**Python (verified public re-export):**

```python
from n4m.decomposition import FlexibleSVD
```

Source signature: [`FlexibleSVD()`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/_impl/feature_extraction.py#L211).

**R** · [Usage example](https://methods.nirs4all.org/methods/pp_flex_svd.html#panel-r) · [Binding source](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L1573)

**MATLAB / Octave** · [Usage example](https://methods.nirs4all.org/methods/pp_flex_svd.html#panel-matlab) · [Binding source](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/RolePipeline.m)

## Explanations

### Bibliographic source

Eckart & Young (1936), *The approximation of one matrix by another of lower rank*, Psychometrika 1, 211–218, https://doi.org/10.1007/BF02288367.

### Mathematical principle

Compact SVD factorizes the uncentered input as $X=U\Sigma V^T$ and emits the first $k$ coordinates $XV_k$. A parameter at least one is truncated to an integer rank; a parameter in $(0,1)$ selects the smallest rank reaching that fraction of total column variance using the projected-component variance ratios. The default `sign_orientation=left` makes the largest-magnitude element of the left singular vector positive. `sign_orientation=right` uses the first largest-magnitude element of the right vector, the scikit-learn TruncatedSVD convention.

### Appropriate uses

Low-rank compression when retaining the mean direction is intentional and rank should be chosen directly or from a variance target.

### Limits and validation

Uncentered SVD can devote its first direction to mean offset and is scale-sensitive. The fractional criterion is based on projected variance rather than simply squared singular-value energy, and fitting must remain inside validation folds.

### Implementation

Use `n4m.roles.FlexibleSVD` in Python or `n4m_flexible_svd` in R to set `sign_orientation`. The factorization and transform are in `flexible_svd.c`.

The ABI-2 implementation is the `n4m_decomposition_flexible_svd_*` lifecycle in libn4m.

### Sources and provenance

https://doi.org/10.1007/BF02288367; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/preprocessing/feature_selection/flexible_svd.c

## Qualification

Primary reference: sklearn.decomposition.TruncatedSVD (direct scores) 1.9.1.
Integer component count below the smaller matrix dimension, separated singular values and a separated largest-magnitude loading in each retained right singular vector. Native sign_orientation=right. Fractional retention uses a native analytic witness.

[Package source or manual](https://scikit-learn.org/stable/modules/generated/sklearn.decomposition.TruncatedSVD.html)

scikit-learn 1.9.1 TruncatedSVD with algorithm=arpack, tol=0 and random_state=20. All three direct signed held-out comparisons pass at atol 1e-12 and rtol 1e-10, with max absolute 1.20e-14 and max relative 8.82e-14.

- Secondary: ml-matrix SingularValueDecomposition 6.15.1 (`equivalent-on-domain`). Uncentered leading two right singular directions, sign-aligned scores.

- Secondary: Octave svd 10.3.0 (`equivalent-on-domain`). Two uncentered sign-aligned scores.

- Secondary: base::svd 4.3.3 (`equivalent-on-domain`). Two uncentered sign-aligned scores.

- Secondary: numpy linalg.svd 2.4.6 (`equivalent-on-domain`). Two uncentered sign-aligned scores.

Right-vector orientation with ARPACK at tol=0 and random_state=20. Gaussian (18, 8), (8, 18) and (24, 12) calibration matrices retain 3, 2 and 4 separated components respectively.
Complete held-out array.

All three signed held-out comparisons pass at elementwise atol 1e-12 + rtol 1e-10 (1.20e-14 max absolute, 8.82e-14 max relative).
`benchmarks/cross_binding/tests/test_s20b_published.py:test_integer_svd`

A diagonal variance spectrum with a retention target of 0.8.
One component with the known scores up to sign.

Exact comparison or explicit floating-point tolerance in the witness.
`bindings/python/tests/test_s20b_analytic_witnesses.py:test_fractional_svd_retains_only_the_dominant_variance_axis`


---

_See also_: [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)