# `pls_logistic` — PLS-logistic regression

_Group_: **Classification & GLM** · _Registry tolerance_: `1e-08`
 · [Qualification](#qualification)

## Description

PLS-Logistic — Logistic regression on PLS scores

> **Registry note** — Strict parity uses SIMPLS and an independent SciPy fit of the baseline-class ridge softmax score equations.

### Parameters

| Name | Type | Default | Notes |
|------|------|---------|-------|
| `n_components` | `int` | `3` | registry benchmark cell value |
| `n_classes` | `int` | `3` | registry benchmark cell value |

## Explanations

### Bibliographic source

Bastien, P., Esposito Vinzi, V. & Tenenhaus, M. (2005). *PLS generalised linear regression*. Computational Statistics & Data Analysis 48(1), 17–46. Verified primary link: [https://doi.org/10.1016/j.csda.2004.02.005](https://doi.org/10.1016/j.csda.2004.02.005).

### Mathematical principle

The implementation extracts a fixed PLS score matrix, then fits a ridge-regularized multinomial logistic model on those scores with Newton updates and a softmax likelihood. Unlike iterative PLS-GLR variants, it does not recompute PLS directions from an IRLS working response.

### Appropriate uses

Multiclass probabilistic classification with a linear softmax model on a fixed PLS score representation.

### Limits and validation

The softmax head uses fixed PLS scores, free intercepts and a slope penalty of 1e-4. The component count needs validation.

### Implementation

Probabilities are produced by the multinomial softmax head in `cpp/src/core/pls_logistic.cpp`. Component count, regularization, and convergence settings all affect calibration.

### Sources and provenance

Current implementation: [cpp/src/core/pls_logistic.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/pls_logistic.cpp).

## Qualification

The primary reference uses sklearn.cross_decomposition.PLSRegression + sklearn.linear_model.LogisticRegression (composed stock primitives).
Binary class labels from normalized one-component PLS scores with unpenalized intercept and slope penalty 1e-4.

Baseline logit equals zero and posterior probabilities sum to one.
The complete analytic invariant of the fixture.

Compare to the stated analytic result within the tolerance asserted by the witness.
`bindings/python/tests/test_s17a_analytic_witnesses.py:test_pls_logistic_baseline_and_posterior_normalization`


### API and bindings

**C ABI (ABI 2):** [`n4m_estimators_pls_logistic_fit`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/estimators/classification.h#L86). Use the linked public header for the exact signature, configuration, and result handles.

**Python:** no current AST-verified public `n4m` re-export was found for this method. The linked C ABI above is the documented surface in this checkout.

**R (source-verified):** [`pls_logistic_fit(X, y_labels, n_components, n_classes = NULL)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/methods_extra.R).

The source signature has additional required inputs, so no example call is fabricated.

**MATLAB / Octave (source-verified):** [`pls_logistic(X, y_labels, n_components, n_classes)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/pls_logistic.m).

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