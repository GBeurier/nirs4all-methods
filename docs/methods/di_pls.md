# `di_pls` — Domain-Invariant PLS (di-PLS)

_Group_: **Calibration transfer** · _Registry tolerance_: `1e-10`
 · [Qualification](#qualification)

## Description

Domain-invariant PLS

> **Registry note** — Stock diPLSlib DIPLS with target-mean rescaling. See the strict multi-component failures.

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

Nikzad-Langerodi, R., Zellinger, W., Lughofer, E. & Saminger-Platz, S. (2018). *Domain-Invariant Partial Least Squares Regression*. Analytical Chemistry 90(11), 6693–6701. [DOI 10.1021/acs.analchem.8b00498](https://doi.org/10.1021/acs.analchem.8b00498).

### Mathematical principle

Centre source and target predictors separately. Penalize directions that carry unequal covariance across the two domains using the absolute eigenvalues of their covariance difference. After each component, deflate each domain using its own scores and loadings. Use the target predictor mean when predicting in the target domain.

Let $C_s,C_t$ be covariance matrices of the separately centred source and target predictors. For eigendecomposition $C_s-C_t=U\operatorname{diag}(d)U^\top$, penalize a direction $w$ using $w^\top U\operatorname{diag}(|d|)U^\top w$. This penalizes discrepancy in either direction.

### Appropriate uses

Transfer a PLS calibration to a new spectral domain using unlabeled target-domain spectra.

Use when source labels are available but the target cohort is unlabeled. Include only eligible target spectra inside each training fold when estimating the adaptation.

### Limits and validation

Seeds 341 and 343 pass with maximum absolute error 4.45e-15 and relative error 5.62e-14.
Seeds 342 and 344 trigger the stock zero-sum defect and differ by up to 0.03436 absolute
and 0.01444 relative. Native uses the eigensolver precision floor for the covariance penalty.

### Implementation

The n4m fit uses the source response and a separate predictor block `X_target` to estimate
target-domain centring and the covariance penalty. [Native
implementation](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/model.cpp).

diPLSlib 2.5.0 uses `centering=True`, `rescale="Target"`, `A=n_components` and
`l=di_lambda`, with the source predictors also passed as `xs` and one unlabeled target
array as `xt`. Its target-array branch skips deflation when the residual block sums to zero,
even with nonzero target scores. With a positive penalty, such fits are outside the qualified
domain if the skipped update can affect a later component.

### Sources and provenance

Current implementation: [cpp/src/core/model.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/model.cpp).

## Qualification

Primary reference: diPLSlib.models.DIPLS 2.5.0.
Centered, unscaled PLS1 with a single unlabeled target array and rescale='Target'. A=n_components and l=di_lambda. With positive penalty, exclude cases where a zero sum causes stock diPLSlib to skip nonzero target deflation before a later component. Tested with scikit-learn 1.7.2 and NumPy 2.4.6.

[Package source or manual](https://di-pls.readthedocs.io/en/latest/_modules/diPLSlib/models.html)

Centered, unscaled PLS1 with one unlabeled target array and rescale='Target'. A=n_components and l=di_lambda. The reference domain excludes fits where the stock zero-sum guard skips target deflation relevant to a later regularized component. Tested with scikit-learn 1.7.2 and NumPy 2.4.6.
Held-out predictions.

Both eligible seeds (341 and 343) pass. Maximum absolute 4.45e-15 and relative 5.62e-14. Seeds 342 and 344 reproduce the package defect and are outside the reference domain. Elementwise atol 1e-12 + rtol 1e-10.
`benchmarks/cross_binding/tests/test_model_references.py:test_adapter_matches_its_declared_status`


### API and bindings

**C ABI (ABI 2):** [`n4m_domain_adaptation_di_pls_fit`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/domain_adaptation.h#L186). Use the linked public header for the exact signature, configuration, and result handles.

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

- Qualification is declared in the method's qualification section.

:::

### Benchmarks

_This source page has no benchmark results. Qualified documentation builds add the recorded scenarios here._

---

_See also_: [benchmark overview](../benchmarks/overview.md) · [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)