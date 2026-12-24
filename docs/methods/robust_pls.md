# `robust_pls` — Robust PLS (Partial Robust M-regression)

_Group_: **Robust / weighted** · _Registry tolerance_: `1e-08`
 · _Parity reference_: **published reference, recorded draws** (chemometrics::prm (returned coefficients))

## Description

Robust PLS (Partial Robust M-regression, Serneels 2005)

### Parameters

| Name | Type | Default | Notes |
|------|------|---------|-------|
| `n_components` | `int` | `2` | Number of latent components extracted (k). |
| `huber_k` | `double` | `1.345` | Huber threshold (in residual-stdev units) controlling IRLS reweighting; smaller = more robust. |
| `max_irls_iter` | `int` | `5` | Maximum IRLS reweighting iterations. |
| `center_x` | `bool` | `True` | Subtract the column mean of X before fitting. |
| `scale_x` | `bool` | `False` | Standardize X columns to unit variance before fitting. |
| `center_y` | `bool` | `True` | Subtract the column mean of y before fitting. |
| `scale_y` | `bool` | `False` | Standardize y columns to unit variance before fitting. |
| `weighting` | `enum` | `prm` | Choices: prm, huber, tukey |
| `tol` | `double` | `0.0` | Convergence tolerance for iterative solvers (NIPALS / power-iteration). |
| `X` | `—` | `required` | current public binding signature |
| `y` | `—` | `required` | current public binding signature |

### Presets

`preset="<id>"` applies the values below. Fixed values are the package's conventions; an explicit other value is refused. Defaults are package argument defaults that an explicit value overrides. An explicit value equal to the catalog default counts as unset under a preset; use `preset="none"` to run with explicit options only.

| Preset | Reference | Fixed | Defaults |
|---|---|---|---|
| `chemometrics_1_4_4` | chemometrics 1.4.4 prm (score medians repeated in column-major order; the fit depends on the row order) | `score_centring=recycled_medians` | `huber_k=4.0`, `max_irls_iter=30` |

## Explanations

### Bibliographic source

Serneels, S., Croux, C., Filzmoser, P. & Van Espen, P. J. (2005). *Partial robust M-regression*. Chemometrics and Intelligent Laboratory Systems 79(1--2), 55--64. DOI [10.1016/j.chemolab.2005.04.007](https://doi.org/10.1016/j.chemolab.2005.04.007).

### Mathematical principle

The default robust path follows a partial robust M-regression style iteration: residual and leverage information update Fair robustness weights before weighted latent fits. Fair weights decay smoothly rather than clipping residual influence at the Huber threshold.

### Appropriate uses

Calibration containing moderate response or leverage contamination where robust residual weighting is justified.

### Limits and validation

The default PRM-style path uses Fair weights and reinterprets huber_k as its tuning constant; Huber IRLS is available only in legacy mode. `chemometrics::prm` subtracts the medians of the scores in column-major order, so with two or more components its fit depends on the order of the rows. The default subtracts from each score its own median, as published; `preset=chemometrics_1_4_4` agrees with the package.

### Implementation

PRM centres each training column at its median by default, matching the preprocessing of `chemometrics::prm(opt="median")`. Both scale flags default to false. An enabled scale flag divides the corresponding columns by their MAD, with R's factor 1.4826 and unit scaling for zero MAD. Centre flags control the median subtraction. The weighted latent fits reuse that preprocessing without re-centring. The public `huber_k` is the Fair tuning constant in PRM mode. The legacy branch performs Huber IRLS.

### Sources and provenance

Current implementation: [cpp/src/core/extra_pls.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/extra_pls.cpp).

## Qualification

Primary reference: chemometrics::prm (returned coefficients) 1.4.4.
PRM on raw predictors and one response with scale_x=scale_y=FALSE and median centering, preset chemometrics_1_4_4. Use fairct=huber_k=4, max_irls_iter=30 and usesvd=FALSE.

[Package source or manual](https://rdrr.io/cran/chemometrics/man/prm.html)

PRM on raw predictors and one response with scale_x=scale_y=FALSE and median centering, preset chemometrics_1_4_4. Use fairct=huber_k=4, max_irls_iter=30 and usesvd=FALSE.
The returned coefficient vector.

Six cells pass, maximum absolute 1.44e-15 and relative 1.76e-14. Elementwise atol 1e-12 + rtol 1e-10.
`benchmarks/cross_binding/tests/test_model_references.py:test_adapter_matches_its_declared_status`


### API and bindings

**C ABI (ABI 2):** [`n4m_estimators_robust_pls_fit`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/estimators/regression.h#L101). Use the linked public header for the exact signature, configuration, and result handles.

**Python (verified public re-export):**

```python
from n4m.estimators.regression.robust import robust_pls
result = robust_pls(X, y)
```

Source signature: `robust_pls(X, y, *, huber_k: float = 1.345, max_irls_iter: int = 5, n_components: int = 2, center_x: bool | None = None, scale_x: bool | None = False, center_y: bool | None = None, scale_y: bool | None = False)` ([`n4m/_impl/native.py`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/_impl/native.py#L8788)).

**R (source-verified):** [`robust_pls(formula, data, ncomp = 2L, huber_k = 1.345, max_irls_iter = 20L, na.action = stats::na.omit)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/sklearn_extra.R).

**MATLAB / Octave (source-verified):** [`robust_pls(X, Y, n_components, huber_k, max_irls_iter)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/robust_pls.m).

**Registry parity references** 📐

:::{card}
:class-card: external-refs

- 📐 **Primary** — chemometrics::prm (returned coefficients) (R, authors-code): Six cells pass, maximum absolute 1.44e-15 and relative 1.76e-14.. The native and published calls use the same calibration matrix.

- **Parity evidence** — Six cells pass, maximum absolute 1.44e-15 and relative 1.76e-14. Elementwise atol 1e-12 + rtol 1e-10. `benchmarks/cross_binding/tests/test_model_references.py:test_adapter_matches_its_declared_status`; protocol in [selector published references](../parity/selector_published_references.md). Timings and the per-case comparison are in the anchored campaign.

:::

### Benchmarks

_This source page has no benchmark results. Qualified documentation builds add the recorded scenarios here._

---

_See also_: [benchmark overview](../benchmarks/overview.md) · [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)