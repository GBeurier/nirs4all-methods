# `pls_glm` — PLS generalized linear regression

_Group_: **Classification & GLM** · _Registry tolerance_: `1e-06`

## Description

PLS-GLM (§5) — softmax/Poisson IRLS on PLS scores

> **Registry note** — Related R plsRglm; native PLS score extraction and GLM conventions are explicit.

### Parameters

| Name | Type | Default | Notes |
|------|------|---------|-------|
| `n_components` | `int` | `4` | registry benchmark cell value |
| `n_targets` | `int` | `3` | registry benchmark cell value |
| `poisson` | `int` | `0` | registry benchmark cell value |

## Explanations

### Bibliographic source

Bastien, P., Esposito Vinzi, V. & Tenenhaus, M. (2005). *PLS generalised linear regression*. Computational Statistics & Data Analysis 48(1), 17--46. DOI [10.1016/j.csda.2004.02.005](https://doi.org/10.1016/j.csda.2004.02.005).

### Mathematical principle

Component $k$ weights column $j$ by the coefficient of the deflated $\mathbf X_j$ in the GLM of $y$ on $(1,\mathbf t_1,\dots,\mathbf t_{k-1},\mathbf X_j)$; the normalized weights give the score $\mathbf t_k$ and $\mathbf X$ is deflated on it. A final GLM of $y$ on $(1,\mathbf T)$ with the identity, log or logit link is folded back to the input scale through $\mathbf W(\mathbf P^\top\mathbf W)^{-1}$.

### Appropriate uses

Generalized linear regression of continuous (Gaussian), count (Poisson) or proportion (binomial) responses on many collinear spectral predictors.

### Limits and validation

Weights come from one GLM fit per column and component, so the Poisson and binomial fits cost p IRLS solves per component; X is not scaled (plsRglm scaleX = FALSE), and separable binomial data make the logit coefficients diverge.

### Implementation

One model per response column, as plsRglm with scaleX = FALSE: Gaussian weights use the closed-form partial regression, Poisson and binomial weights and the final score model use IRLS as R stats::glm.fit runs it (start, at most `max_iter` steps, stop when the relative deviance change is below `tol`; defaults 25 and 1e-8, the glm.control defaults). Predictions are the mean response $g^{-1}(\mathbf X\mathbf B+b_0)$.

### Sources and provenance

Current implementation: [cpp/src/core/extra_pls.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/extra_pls.cpp).


### API and bindings

**C ABI (ABI 2):** [`n4m_estimators_pls_glm_fit`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/estimators/regression.h#L311). Use the linked public header for the exact signature, configuration, and result handles.

**Python:** no current AST-verified public `n4m` re-export was found for this method. The linked C ABI above is the documented surface in this checkout.

**R (source-verified):** [`pls_glm(formula, data, ncomp = 2L, family = "gaussian", na.action = stats::na.omit)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/sklearn_methods.R).

The source signature has additional required inputs, so no example call is fabricated.

**MATLAB / Octave (source-verified):** [`pls_glm(X, Y, n_components, family)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/pls_glm.m).

The source signature has additional required inputs, so no example call is fabricated.

**Registry parity references** 📐

:::{card}
:class-card: external-refs

- 📐 **`ref.r_plsrglm`** (R · r) — `plsRglm` 1.7.0 · strict (rmse_rel ≤ 1e-06) — R `plsRglm::plsRglm` (Bastien, Vinzi & Tenenhaus 2005) with the `pls-glm-gaussian` / `pls-glm-poisson` family. The native n4m kernel implements the same algorithm (ABI 2.13).

:::

### Benchmarks

_This source page has no benchmark results. Qualified documentation builds add the recorded scenarios here._

---

_See also_: [benchmark overview](../benchmarks/overview.md) · [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)