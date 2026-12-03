# `di_pls` — Domain-Invariant PLS (di-PLS)

_Group_: **Calibration transfer** · _Registry tolerance_: `1e-06`

## Description

Domain-invariant PLS

> **Registry note** — Python `diPLSlib.models.DIPLS` (B-Analytics; Nikzad-Langerodi 2018 authors). pls4all `di_pls_fit` defaults to the diPLSlib algorithm (centered NIPALS, convex-relaxation penalty, target-mean rescale) — bit-for-bit parity with `DIPLS(centering=True, rescale='Target')`. Set `cfg.di_pls_legacy = 1` to fall back to the pre-0.97.4 SIMPLS direction projection.

### Parameters

| Name | Type | Default | Notes |
|------|------|---------|-------|
| `X_source` | `—` | `required` | current public binding signature |
| `y_source` | `—` | `required` | current public binding signature |
| `X_target` | `—` | `required` | current public binding signature |
| `n_components` | `int` | `2` | current public binding signature |
| `di_lambda` | `float` | `1.0` | current public binding signature |

## Explanations

### Bibliographic source

Nikzad-Langerodi, R., Zellinger, W., Saminger-Platz, S. & Moser, B. A. (2018). *Domain-invariant partial-least-squares regression*. Analytical Chemistry 90(11), 6693–6701. Verified primary link: [https://doi.org/10.1021/acs.analchem.8b00498](https://doi.org/10.1021/acs.analchem.8b00498).

### Mathematical principle

Calibration transfer methods reconcile spectra acquired on different instruments or under different environmental conditions. di-PLS does this by augmenting the PLS objective with a domain-discrepancy penalty: $\mathcal{L}(\mathbf{w}) = -\operatorname{Cov}(\mathbf{X}_s\mathbf{w}, \mathbf{y}_s)^2 + \lambda \,\mathrm{MMD}^2(\mathbf{X}_s\mathbf{w}, \mathbf{X}_t\mathbf{w})$, where $(\mathbf{X}_s, \mathbf{y}_s)$ is a labelled source domain, $\mathbf{X}_t$ is an unlabelled target domain and MMD is the maximum mean discrepancy.

Minimising $\mathcal{L}$ produces latent directions $\mathbf{w}$ that simultaneously **predict $y$ in the source** and have **matched distributions across domains**. The model is therefore robust to drift between calibration and prediction sets without requiring labels on the target domain.

Computational cost is dominated by the MMD term, which is $O((n_s + n_t)^2)$ in a naive implementation; pls4all uses a linear-kernel MMD which reduces this to $O((n_s + n_t) p)$.

$\lambda$ controls the bias–transferability trade-off: $\lambda = 0$ recovers vanilla PLS on the source, large $\lambda$ shrinks toward a domain-aligned but potentially under-predictive model.

### Appropriate uses

Adapting a linear calibration across labelled source and target domains with different predictor distributions.

### Limits and validation

Domain-alignment penalties can remove predictive variation; target information and tuning must remain inside validation folds.

### Implementation

`n4m_domain_adaptation_di_pls_fit` — requires `X_target` at fit time. Reference: Python `diPLSlib.models.DIPLS` (Nikzad-Langerodi authors). The pls4all variant matches diPLSlib's `rescale='Target'` source-centred default.

### Sources and provenance

Current implementation: [cpp/src/core/extra_pls.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/extra_pls.cpp).


### API and bindings

**C ABI (ABI 2):** [`n4m_domain_adaptation_di_pls_fit`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/domain_adaptation.h#L130). Use the linked public header for the exact signature, configuration, and result handles.

**Python (verified public re-export):**

```python
from n4m.domain_adaptation.invariant import di_pls
```

Source signature: `di_pls(X_source, y_source, *, X_target, n_components: int = 2, di_lambda: float = 1.0)` ([`n4m/_impl/native.py`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/_impl/native.py#L8691)).

The scikit-learn-compatible `n4m.domain_adaptation.invariant.DIPLS` estimator accepts `fit(X_source, y_source, X_target=X_target)` and predicts fresh spectra from native input-space coefficients. The unlabeled target cohort contributes to training and must be chosen within each validation fold; it is not stored in the fitted estimator. Cross-language retraining therefore still requires the original target cohort.

**R (source-verified):** [`di_pls(formula, data, ncomp = 2L, X_target, di_lambda = 1.0, na.action = stats::na.omit)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/sklearn_methods.R).

The source signature has additional required inputs, so no example call is fabricated.

**MATLAB / Octave (source-verified):** [`di_pls(X_source, Y_source, n_components, X_target, di_lambda)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/di_pls.m).

The source signature has additional required inputs, so no example call is fabricated.

**Registry parity references** 📐

:::{card}
:class-card: external-refs

- 📐 **`ref.python_diplslib`** (python · python) — `diPLSlib` 2.5.0 · strict (rmse_rel ≤ 1e-06) — Python `diPLSlib.models.DIPLS` (B-Analytics; Nikzad-Langerodi 2018 authors). Same di-PLS penalty applied during deflation; centering / target rescaling differ slightly, so tolerance is widened.

:::

### Benchmarks

_This source page has no benchmark results. Qualified documentation builds add the recorded scenarios here._

---

_See also_: [benchmark overview](../benchmarks/overview.md) · [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)