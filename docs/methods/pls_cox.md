# `pls_cox` — Deviance-residual PLS-Cox regression

_Group_: **Classification & GLM** · _Registry tolerance_: `1e-06`

## Description

PLS-Cox (§5) — Cox PH on PLS scores

> **Registry note** — Strict parity uses R pls and survival with Breslow ties. Strictly separated risk sets require a typed refusal.

### Parameters

| Name | Type | Default | Notes |
|------|------|---------|-------|
| `n_components` | `int` | `4` | registry benchmark cell value |
| `n_classes` | `int` | `2` | registry benchmark cell value |

## Explanations

### Bibliographic source

Bastien, P. (2008). *Deviance residuals based PLS regression for censored data in high dimensional setting*. Chemometrics and Intelligent Laboratory Systems 91(1), 78--86. DOI [10.1016/j.chemolab.2007.09.009](https://doi.org/10.1016/j.chemolab.2007.09.009).

### Mathematical principle

The deviance residuals $d_i$ of the null Cox model (Breslow cumulative hazard $\hat H_0$, martingale residual $m_i=\delta_i-\hat H_0(t_i)$) summarize the censored response. PLS components $\mathbf T=\mathbf X_s\mathbf W(\mathbf P^\top\mathbf W)^{-1}$ are extracted from the standardized predictors against $d$, and a Cox model $\lambda(t\mid\mathbf t)=\lambda_0(t)\exp(\mathbf t^\top\boldsymbol\beta)$ is fitted on the scores. The risk score of a new row is its linear predictor.

### Appropriate uses

Risk scores for right-censored survival times from high-dimensional spectra, where a direct Cox model is not identifiable.

### Limits and validation

Predictions are linear risk scores. Ties use the Breslow risk sets. When an event direction strictly orders every nontrivial risk set, the unpenalized likelihood has no finite optimum and the fit returns N4M_ERR_CONVERGENCE_FAILED.

### Implementation

X is standardized with the population standard deviation, the null-model deviance residuals are centred and regressed on it by NIPALS PLS1, and the Breslow partial likelihood is maximized on the scores by Newton-Raphson (at most `max_iter` steps, tolerance `tol`). The estimator role takes Y = (time, event) and keeps input-scale coefficients and the X mean. Strict parity uses R pls and survival with Breslow ties. Qualification of the separated test case uses a risk-set ordering certificate.

### Sources and provenance

Current implementation: [cpp/src/core/extra_pls.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/extra_pls.cpp).


### API and bindings

**C ABI (ABI 2):** [`n4m_estimators_pls_cox_fit`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/estimators/survival.h#L25). Use the linked public header for the exact signature, configuration, and result handles.

**Python:** no current AST-verified public `n4m` re-export was found for this method. The linked C ABI above is the documented surface in this checkout.

**R (source-verified):** [`pls_cox_fit(X, n_components, survival_times, event_indicators)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/methods_extra.R).

The source signature has additional required inputs, so no example call is fabricated.

**MATLAB / Octave (source-verified):** [`pls_cox(X, n_components, survival_times, event_indicators)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/pls_cox.m).

The source signature has additional required inputs, so no example call is fabricated.

**Registry parity references** 📐

:::{card}
:class-card: external-refs

- 📐 **`ref.python_numpy`** (python · numpy) — `numpy` 1.26.4 · diagnostic comparison — Historical NumPy implementation for comparison on tie-free datasets. On separated data it returns an iterate even when the unpenalized likelihood has no finite optimum.

- 📐 **`ref.r_pls_survival`** (R · r) — `pls+survival` 2.8.5+3.8.3 · strict (rmse_rel ≤ 1e-06) — R survival null deviance residuals, pls orthogonal-scores PLS, and survival::coxph with Breslow ties. quadprog 1.5.8 resolves a strict risk-set ordering certificate for separated input.

:::

### Benchmarks

_This source page has no benchmark results. Qualified documentation builds add the recorded scenarios here._

---

_See also_: [benchmark overview](../benchmarks/overview.md) · [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)