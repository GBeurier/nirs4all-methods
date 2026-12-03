# `weighted_pls` — Sample-weighted PLS

_Group_: **Robust / weighted** · _Registry tolerance_: `1e-08`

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

The fit returns a replayable $p\times q$ global coefficient matrix together with X and Y means, and the C API packs coefficients, means, and predictions for ordinary out-of-sample use. The historical statement that no global coefficient export is available is incorrect.

### Sources and provenance

Current implementation: [cpp/src/core/extra_pls.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/extra_pls.cpp).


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

- 📐 **`ref.python_scikit_learn`** (python · python) — `scikit-learn` 1.4.2 · strict (rmse_rel ≤ 1e-08) — Weighted PLS computed via sklearn PLSRegression on the sqrt(w)-prescaled centered (X, Y). sklearn is the external PLS engine; the row-scaling is a standard preconditioning step that is mathematically equivalent to weighted PLS.

:::

### Benchmarks

_This source page has no benchmark results. Qualified documentation builds add the recorded scenarios here._

---

_See also_: [benchmark overview](../benchmarks/overview.md) · [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)