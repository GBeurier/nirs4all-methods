# `di_pls` — Domain-Invariant PLS (di-PLS)

_Group_: **Calibration transfer** · _Registry tolerance_: `1e-10`
 · _Parity reference_: **published reference, recorded draws** (diPLSlib.models.DIPLS)

## Description

Domain-invariant PLS

> **Registry note** — Stock diPLSlib DIPLS with target-mean rescaling. See the strict multi-component failures.

### Parameters

| Name | Type | Default | Notes |
|------|------|---------|-------|
| `n_components` | `int` | `2` | Number of latent components extracted (k). |
| `di_lambda` | `double` | `1.0` | Domain-invariance penalty weight balancing covariance alignment vs response fit. |
| `target_deflation` | `enum` | `nonzero_score` | Choices: nonzero_score, nonzero_sum |
| `X_source` | `—` | `required` | current public binding signature |
| `y_source` | `—` | `required` | current public binding signature |
| `X_target` | `—` | `required` | current public binding signature |

### Presets

`preset="<id>"` applies the values below. Fixed values are the package's conventions; an explicit other value is refused. Defaults are package argument defaults that an explicit value overrides. An explicit value equal to the catalog default counts as unset under a preset; use `preset="none"` to run with explicit options only.

| Preset | Reference | Fixed | Defaults |
|---|---|---|---|
| `diplslib_2_5` | diPLSlib 2.5.0 DIPLS with a single target matrix | `target_deflation=nonzero_sum` | — |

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

Seeds 341, 343 and 344 pass with maximum absolute error 4.45e-15. Seed 344 has a mirrored
target with exact zero sum. On seed 342 only the package obtains a rounded zero after the
first update. The 50- and 80-digit paper controls agree with Methods within 1.34e-15 and
differ from diPLSlib by up to 0.0016311.

### Implementation

The n4m fit uses the source response and a separate predictor block `X_target` to estimate
target-domain centring and the covariance penalty. [Native
implementation](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/model.cpp).

diPLSlib 2.5.0 uses `centering=True`, `rescale="Target"`, `A=n_components` and
`l=di_lambda`, with the source predictors also passed as `xs` and one unlabeled target
array as `xt`. Its target-array branch skips deflation when the residual block sums to zero,
even with nonzero target scores. Use `preset=diplslib_2_5` for this rounding-sensitive guard.

### Sources and provenance

Current implementation: [cpp/src/core/model.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/model.cpp).

## Qualification

Primary reference: diPLSlib.models.DIPLS 2.5.0.
Centered, unscaled PLS1 with one unlabeled target array and rescale='Target'. A=n_components and l=di_lambda. The preset diplslib_2_5 requires a nonzero sum of the target residual before deflation.

[Package source or manual](https://di-pls.readthedocs.io/en/latest/_modules/diPLSlib/models.html)

Centered, unscaled PLS1 with one unlabeled target array and rescale='Target'. A=n_components and l=di_lambda. The preset diplslib_2_5 skips deflation when the sum of the target residual is zero. This guard can depend on rounding. Tested with scikit-learn 1.7.2 and NumPy 2.4.6.
Held-out predictions.

Compare all seeds, including both guard probes 342 and 344. Elementwise atol 1e-12 + rtol 1e-10.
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

- 📐 **Primary** — diPLSlib.models.DIPLS (Python, authors-code): Seeds 341, 343 and 344 pass. The mirrored target of seed 344 has exact zero sum. Seed 342 yields a rounded zero in diPLSlib only. Its disagreement is measured against an independent 50- and 80-digit deflation control.. The native and published calls use the same calibration matrix.

- **Parity evidence** — Compare all seeds, including both guard probes 342 and 344. Elementwise atol 1e-12 + rtol 1e-10. `benchmarks/cross_binding/tests/test_model_references.py:test_adapter_matches_its_declared_status`; protocol in [selector published references](../parity/selector_published_references.md). Timings and the per-case comparison are in the anchored campaign.

:::

### Benchmarks

_This source page has no benchmark results. Qualified documentation builds add the recorded scenarios here._

---

_See also_: [benchmark overview](../benchmarks/overview.md) · [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)