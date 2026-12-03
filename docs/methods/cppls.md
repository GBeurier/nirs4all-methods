# `cppls` — Canonical Powered PLS (CPPLS)

_Group_: **Core PLS** · _Registry tolerance_: `1e-08`

## Description

CPPLS (Canonical Powered PLS, Indahl Liland & Næs 2009)

> **Registry note** — R `pls::cppls 2.9.0` Canonical Powered PLS (lower=upper=0.5 default reduces to NIPALS PLS1 with X-only deflation for q=1). pls4all matches at ~8e-16. SIMPLS column-σ^γ variant via cfg.solver = SIMPLS.

### Parameters

| Name | Type | Default | Notes |
|------|------|---------|-------|
| `X` | `—` | `required` | current public binding signature |
| `y` | `—` | `required` | current public binding signature |
| `gamma` | `float` | `0.5` | current public binding signature |
| `n_components` | `int` | `2` | current public binding signature |

## Explanations

### Bibliographic source

Indahl, U. G., Liland, K. H. & Næs, T. (2009). *Canonical partial least squares---a unified PLS approach to classification and regression problems*. Journal of Chemometrics 23(9--10), 495--504. DOI [10.1002/cem.1243](https://doi.org/10.1002/cem.1243).

### Mathematical principle

Canonical Powered PLS combines PLS covariance information with a canonical-correlation criterion so that multivariate or class-coded responses can guide a common latent space. In the current default implementation, components are extracted from the centred X--Y cross-product and X is deflated after each score. This is the CPPLS family implemented by R `pls::cppls`, rather than the unrelated 2005 $\operatorname{sign}(X^Ty)|X^Ty|^\gamma$ formula formerly shown here.

### Appropriate uses

Classification or multivariate calibration where Canonical Powered PLS response weighting is useful.

### Limits and validation

In the default path gamma is recorded but does not alter the fit; only the legacy SIMPLS path applies a gamma-dependent column rescaling.

### Implementation

The default Canonical Powered PLS path records gamma but does not currently use it in component extraction. Only the explicitly selected legacy SIMPLS branch applies gamma as a column-standard-deviation power rescaling; it still does not implement the formerly documented closed form.

### Sources and provenance

Current implementation: [cpp/src/core/extra_pls.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/extra_pls.cpp).


### API and bindings

**C ABI (ABI 2):** [`n4m_estimators_cppls_fit`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/estimators/regression.h#L68). Use the linked public header for the exact signature, configuration, and result handles.

**Python (verified public re-export):**

```python
from n4m.estimators.regression.latent import cppls
result = cppls(X, y)
```

Source signature: `cppls(X, y, *, gamma: float = 0.5, n_components: int = 2)` ([`n4m/_impl/native.py`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/_impl/native.py#L8672)).

**R (source-verified):** [`cppls(formula, data, ncomp = 2L, gamma = 0.5, na.action = stats::na.omit)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/sklearn_methods.R).

The source signature has additional required inputs, so no example call is fabricated.

**MATLAB / Octave (source-verified):** [`cppls(X, Y, n_components, gamma)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/cppls.m).

The source signature has additional required inputs, so no example call is fabricated.

**Registry parity references** 📐

:::{card}
:class-card: external-refs

- 📐 **`ref.r_pls`** (R · r) — `pls` 2.8.5 · strict (rmse_rel ≤ 1e-08) — R `pls::cppls` Canonical Powered PLS (Indahl, Liland & Næs 2009); default lower=upper=0.5 reduces to NIPALS PLS1 with X-only deflation for q=1.

:::

### Benchmarks

_This source page has no benchmark results. Qualified documentation builds add the recorded scenarios here._

---

_See also_: [benchmark overview](../benchmarks/overview.md) · [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)