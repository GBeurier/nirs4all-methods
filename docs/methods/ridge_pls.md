# `ridge_pls` — Ridge-augmented PLS

_Group_: **Regularised** · _Registry tolerance_: `1e-08`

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

The current method augments the centred training problem with $\sqrt{\lambda}\mathbf I_p$ rows in X and matching zero rows in Y, then fits PLS to that augmented problem. Consequently the penalty can alter the latent directions as well as shrink the final regression coefficients.

### Appropriate uses

Stabilizing latent calibration when the predictor cross-product is ill-conditioned.

### Limits and validation

The ridge penalty is applied by augmenting X and Y before PLS, so it changes latent directions as well as coefficient shrinkage.

### Implementation

This augmented-data construction is not equivalent to applying $(\mathbf T^T\mathbf T+\lambda\mathbf I)^{-1}\mathbf T^T\mathbf Y$ after an unchanged PLS score extraction. lambda must be tuned for this implementation.

### Sources and provenance

Current implementation: [cpp/src/core/extra_pls.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/extra_pls.cpp).


### API and bindings

**C ABI (ABI 2):** [`n4m_estimators_ridge_pls_fit`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/estimators/regression.h#L111). Use the linked public header for the exact signature, configuration, and result handles.

**Python (verified public re-export):**

```python
from n4m.estimators.regression.regularized import ridge_pls
result = ridge_pls(X, y)
```

Source signature: `ridge_pls(X, y, *, ridge_lambda: float = 0.1, n_components: int = 2, center_x: bool | None = None, scale_x: bool | None = None, center_y: bool | None = None, scale_y: bool | None = None)` ([`n4m/_impl/native.py`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/_impl/native.py#L8838)).

**R (source-verified):** [`ridge_pls(formula, data, ncomp = 2L, ridge_lambda = 1.0, na.action = stats::na.omit)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/sklearn_extra.R).

The source signature has additional required inputs, so no example call is fabricated.

**MATLAB / Octave (source-verified):** [`ridge_pls(X, Y, n_components, ridge_lambda)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/ridge_pls.m).

The source signature has additional required inputs, so no example call is fabricated.

**Registry parity references** 📐

:::{card}
:class-card: external-refs

- 📐 **`ref.python_scikit_learn`** (python · python) — `scikit-learn` 1.4.2 · strict (rmse_rel ≤ 1e-08) — Ridge-augmented PLS via sklearn PLSRegression on the (X aug, Y aug) matrices — standard data-augmentation trick to fold an L2 penalty into a least-squares-style algorithm.

:::

### Benchmarks

_This source page has no benchmark results. Qualified documentation builds add the recorded scenarios here._

---

_See also_: [benchmark overview](../benchmarks/overview.md) · [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)