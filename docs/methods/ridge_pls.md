# `ridge_pls` — Ridge-augmented PLS

_Group_: **Regularised** · _Registry tolerance_: `1e-08`
 · [Qualification](#qualification)

## Description

Ridge-augmented PLS

> **Registry note** — sklearn PLSRegression on the (X augmented with sqrt(λ)·I, Y augmented with zeros) is the standard data-augmentation trick for L2-penalized PLS. pls4all now defaults to NIPALS on the augmented matrix to match the reference bit-for-bit; SIMPLS on the same augmented matrix introduces a different FP reduction order and diverges by ~1e-3 on small sizes.

### Parameters

| Name | Type | Default | Notes |
|------|------|---------|-------|
| `X` | `—` | `required` | current public binding signature |
| `y` | `—` | `required` | current public binding signature |
| `ridge_lambda` | `float` | `0.1` | current public binding signature |
| `n_components` | `int` | `2` | current public binding signature |
| `center_x` | `bool \| None` | `None` | current public binding signature |
| `scale_x` | `bool \| None` | `None` | current public binding signature |
| `center_y` | `bool \| None` | `None` | current public binding signature |
| `scale_y` | `bool \| None` | `None` | current public binding signature |

## Explanations

### Bibliographic source

Hoerl, A. E. & Kennard, R. W. (1970). *Ridge regression: biased estimation for nonorthogonal problems*. Technometrics 12(1), 55–67. — combined with PLS via Tikhonov regularisation of the inner regression. Verified primary link: [https://doi.org/10.1080/00401706.1970.10488634](https://doi.org/10.1080/00401706.1970.10488634).

### Mathematical principle

The method augments the configured training design with $\sqrt{\lambda}\mathbf I_p$ rows in X and matching zero rows in Y, then fits PLS to that augmented problem. Consequently the penalty can alter the latent directions as well as shrink the final regression coefficients.

### Appropriate uses

Stabilizing latent calibration when the predictor cross-product is ill-conditioned.

### Limits and validation

The ridge penalty is applied by augmenting X and Y before PLS, so it changes latent directions as well as coefficient shrinkage.

### Implementation

The fit honours the requested centring and scaling for X and Y and the selected PLS solver. It fits the augmented matrices without re-centring and maps coefficients back to the original units.

### Sources and provenance

Current implementation: [cpp/src/core/extra_pls.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/extra_pls.cpp).

## Qualification

No published implementation verified. Searched scikit-learn PLSRegression, plsgenomics rpls and dual.spls. The augmented design, zero-augmented target and rank-truncated SIMPLS fit form this method.

- Secondary: pls::plsr(method='simpls', scale=FALSE) 2.8.5 (`equivalent-on-domain`). Parameter subdomain ridge_lambda=0, center_x=center_y=true, scale_x=scale_y=false, one response: predictions equal stock centred unscaled SIMPLS (the zero augmentation rows leave X'X and X'y unchanged). The ridge augmentation itself (ridge_lambda>0) is outside.

A centered rank-one design yields slope xᵀy/(xᵀx + λ).
The complete analytic invariant of the fixture.

Compare to the stated analytic result within the tolerance asserted by the witness.
`bindings/python/tests/test_s17a_analytic_witnesses.py:test_ridge_pls_rank_one_shrinks_the_slope`


### API and bindings

**C ABI (ABI 2):** [`n4m_estimators_ridge_pls_fit`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/estimators/regression.h#L113). Use the linked public header for the exact signature, configuration, and result handles.

**Python (verified public re-export):**

```python
from n4m.estimators.regression.regularized import ridge_pls
result = ridge_pls(X, y)
```

Source signature: `ridge_pls(X, y, *, ridge_lambda: float = 0.1, n_components: int = 2, center_x: bool | None = None, scale_x: bool | None = None, center_y: bool | None = None, scale_y: bool | None = None)` ([`n4m/_impl/native.py`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/_impl/native.py#L8840)).

**R (source-verified):** [`ridge_pls(formula, data, ncomp = 2L, ridge_lambda = 1.0, na.action = stats::na.omit)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/sklearn_extra.R).

The source signature has additional required inputs, so no example call is fabricated.

**MATLAB / Octave (source-verified):** [`ridge_pls(X, Y, n_components, ridge_lambda)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/ridge_pls.m).

The source signature has additional required inputs, so no example call is fabricated.

**Registry parity references** 📐

:::{card}
:class-card: external-refs

- Qualification is declared in the method's qualification section.

:::

### Benchmarks

_This source page has no benchmark results. Qualified documentation builds add the recorded scenarios here._

---

_See also_: [benchmark overview](../benchmarks/overview.md) · [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)