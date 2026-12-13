# `weighted_pls` — Sample-weighted PLS

_Group_: **Robust / weighted** · _Registry tolerance_: `1e-08`
 · [Qualification](#qualification)

## Description

Sample-weighted PLS (sqrt(w)-prescaled NIPALS)

> **Registry note** — sklearn PLSRegression on the sqrt(w)-prescaled centered data is mathematically equivalent to weighted PLS. Both sides default to NIPALS, matching to ~1e-12. SIMPLS is still available as an opt-in via ``cfg.solver = pls4all.Solver.SIMPLS``.

### Parameters

| Name | Type | Default | Notes |
|------|------|---------|-------|
| `X` | `—` | `required` | current public binding signature |
| `y` | `—` | `required` | current public binding signature |
| `sample_weights` | `—` | `None` | current public binding signature |
| `n_components` | `int` | `2` | current public binding signature |
| `center_x` | `bool \| None` | `None` | current public binding signature |
| `scale_x` | `bool \| None` | `None` | current public binding signature |
| `center_y` | `bool \| None` | `None` | current public binding signature |
| `scale_y` | `bool \| None` | `None` | current public binding signature |

## Explanations

### Bibliographic source

Martens, H. & Næs, T. (1989). *Multivariate Calibration*. Wiley. §4.5 'Weighted regression for non-i.i.d. errors'. Verified primary catalogue: [https://search.worldcat.org/title/Multivariate-calibration/oclc/19847282](https://search.worldcat.org/title/Multivariate-calibration/oclc/19847282).

### Mathematical principle

Weighted PLS applies nonnegative row weights when estimating centres and the latent regression. This changes each observation's contribution while retaining one global linear coefficient matrix.

### Appropriate uses

Calibration with known nonnegative sample reliabilities, frequency weights, or deliberate regime reweighting.

### Limits and validation

Weights change the estimand and require substantive justification; zero or extreme weights reduce effective sample size.

### Implementation

The centring and scaling flags control weighted preprocessing of X and Y. The fit multiplies the preprocessed rows by the square roots of their weights and fits PLS without re-centring. It exports a replayable affine coefficient matrix in the original coordinates.

### Sources and provenance

Current implementation: [cpp/src/core/extra_pls.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/extra_pls.cpp).

## Qualification

Primary reference: ikpls.sklearn.PLS 6.3.0.
Resolved one- and two-response weighted calibrations. Nonnegative weights with positive total and enough positive rows for the scaling degrees of freedom.

[Package source or manual](https://pypi.org/project/ikpls/6.3.0/)

profile=ikpls; algorithm=1; matched n_components, center_x, center_y, scale_x, scale_y and ddof. 18/18 portable CLI cells within atol 1e-12 + rtol 1e-10. Maximum absolute 8.79297e-14 and relative 9.32231e-12.

Two 50 × 14 designs with unequal weights, one to three components and scaled profiles with zero-weight rows.
Held-out predictions for centered and uncentered regressions.

18/18 portable CLI cells within atol 1e-12 + rtol 1e-10. Maximum absolute 8.79297e-14 and relative 9.32231e-12.
`benchmarks/cross_binding/tests/test_s17a_published.py:test_published_profile`


### API and bindings

**C ABI (ABI 2):** [`n4m_estimators_weighted_pls_fit`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/estimators/regression.h#L82). Use the linked public header for the exact signature, configuration, and result handles.

**Python (verified public re-export):**

```python
from n4m.estimators.regression.robust import weighted_pls
result = weighted_pls(X, y)
```

Source signature: `weighted_pls(X, y, *, sample_weights = None, n_components: int = 2, center_x: bool | None = None, scale_x: bool | None = None, center_y: bool | None = None, scale_y: bool | None = None)` ([`n4m/_impl/native.py`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/_impl/native.py#L8763)).

**R (source-verified):** [`weighted_pls(formula, data, ncomp = 2L, weights, na.action = stats::na.omit)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/sklearn_methods.R).

The source signature has additional required inputs, so no example call is fabricated.

**MATLAB / Octave (source-verified):** [`weighted_pls(X, Y, n_components, sample_weights)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/weighted_pls.m).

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