# `pls_qda` — PLS-QDA

_Group_: **Classification & GLM** · _Registry tolerance_: `1e-06`
 · _Parity reference_: **published reference, recorded draws** (rchemo::plsqda)

## Description

PLS-QDA (§5) — quadratic discriminant on PLS scores

> **Registry note** — Strict parity uses R SIMPLS and MASS moment-based quadratic discriminant analysis with empirical class priors.

### Parameters

| Name | Type | Default | Notes |
|------|------|---------|-------|
| `n_components` | `int` | `2` | Number of latent components extracted (k). |
| `solver` | `enum` | `simpls` | Choices: simpls, pls2 |
| `n_classes` | `int` | `3` | registry benchmark cell value |

### Presets

`preset="<id>"` applies the values below. Fixed values are the package's conventions; an explicit other value is refused. Defaults are package argument defaults that an explicit value overrides. An explicit value equal to the catalog default counts as unset under a preset; use `preset="none"` to run with explicit options only.

| Preset | Reference | Fixed | Defaults |
|---|---|---|---|
| `rchemo` | rchemo 0.1-4 plsqda (plskern PLS2) | `solver=pls2` | — |

## Explanations

### Bibliographic source

Pérez-Enciso, M. & Tenenhaus, M. (2003). *Prediction of clinical outcome with microarray data: a partial least squares discriminant analysis (PLS-DA) approach*. Human Genetics 112, 581--592. DOI [10.1007/s00439-003-0921-9](https://doi.org/10.1007/s00439-003-0921-9).

### Mathematical principle

PLS first supplies a low-dimensional supervised score space. QDA then estimates a separate mean and sample covariance for each class and compares Gaussian discriminant scores including the empirical log class prior.

### Appropriate uses

Classification on PLS scores when class-specific covariance matrices are supported by enough samples.

### Limits and validation

Class priors are empirical in the current implementation; class-specific covariance estimates can be singular or unstable for small classes.

### Implementation

SIMPLS fits centered one-hot targets. The QDA head uses empirical class priors and sample covariances in latent space. It requires positive definite covariances on the resolved directions. The independent reference uses R pls and MASS.

### Sources and provenance

Current implementation: [cpp/src/core/extra_pls.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/extra_pls.cpp).

## Qualification

Primary reference: rchemo::plsqda 0.1-4.
Resolved one-hot PLS2 scores, proportional priors, no X or Y scaling and nonsingular class covariance estimates.

[Package source or manual](https://github.com/cran/rchemo/blob/0.1-4/R/plsprobda.R)

preset=rchemo; nlv=n_components; prior=prop; Xscaling=Yscaling=none. 6/6 portable CLI cells within atol 1e-12 + rtol 1e-10. Maximum absolute 1.94289e-15 and relative 4.42812e-14.

Two 50 × 14 calibration designs, three ordered classes with unequal counts and one to three components.
Held-out posterior matrix in sorted class order.

6/6 portable CLI cells within atol 1e-12 + rtol 1e-10. Maximum absolute 1.94289e-15 and relative 4.42812e-14.
`benchmarks/cross_binding/tests/test_s17a_published.py:test_published_profile`


### API and bindings

**C ABI (ABI 2):** [`n4m_estimators_pls_qda_fit`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/estimators/classification.h#L48). Use the linked public header for the exact signature, configuration, and result handles.

**Python:** no current AST-verified public `n4m` re-export was found for this method. The linked C ABI above is the documented surface in this checkout.

**R (source-verified):** [`pls_qda_fit(X, y_labels, n_components)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/methods_extra.R).

The source signature has additional required inputs, so no example call is fabricated.

**MATLAB / Octave (source-verified):** [`pls_qda(X, y_labels, n_components)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/pls_qda.m).

The source signature has additional required inputs, so no example call is fabricated.

**Registry parity references** 📐

:::{card}
:class-card: external-refs

- 📐 **Primary** — rchemo::plsqda (R, established-package): preset=rchemo; nlv=n_components; prior=prop; Xscaling=Yscaling=none. 6/6 portable CLI cells within atol 1e-12 + rtol 1e-10. Maximum absolute 1.94289e-15 and relative 4.42812e-14.. The native and published calls use the same calibration matrix.

- **Parity evidence** — 6/6 portable CLI cells within atol 1e-12 + rtol 1e-10. Maximum absolute 1.94289e-15 and relative 4.42812e-14. `benchmarks/cross_binding/tests/test_s17a_published.py:test_published_profile`; protocol in [selector published references](../parity/selector_published_references.md). Timings and the per-case comparison are in the anchored campaign.

:::

### Benchmarks

_This source page has no benchmark results. Qualified documentation builds add the recorded scenarios here._

---

_See also_: [benchmark overview](../benchmarks/overview.md) · [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)