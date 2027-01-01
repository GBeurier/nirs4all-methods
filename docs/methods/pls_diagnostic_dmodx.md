# `pls_diagnostic_dmodx` — DModX (distance to the model in X)

_Group_: **Diagnostic**

## Description

PLS Distance-to-Model X (§9)

### Parameters

This value is one output of the [PLS diagnostics](diagnostics_pls_diagnostics.md), which lists the parameters.

## Explanations

### Bibliographic source

Eriksson, L., Byrne, T., Johansson, E., Trygg, J. & Vikström, C. (2013). *Multi- and Megavariate Data Analysis. Basic Principles and Applications*, 3rd ed., Umetrics Academy, §4.7. Verified primary catalogue: [https://search.worldcat.org/title/891362497](https://search.worldcat.org/title/891362497).

### Mathematical principle

Let Q be an observation's squared X reconstruction residual and let a be the number of components. The implementation reports $\sqrt{Q/(p-a)}/\sigma$, where $\sigma=\sqrt{\sum Q_{ref}/((p-a)(n_{ref}-a-1))}$ when a reference set is supplied.

### Appropriate uses

Standardizing X reconstruction distance for model-population screening.

### Limits and validation

The implementation uses p-a degrees of freedom and a reference residual scale; without reference data sigma is fixed to one.

### Implementation

Valid degrees of freedom require p>a and, for reference scaling, n_ref>a+1. With no reference residuals the implementation sets sigma to one rather than estimating a model-population scale.

### Sources and provenance

Current implementation: [cpp/src/core/pls_diagnostics.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/pls_diagnostics.cpp).


### API and bindings

**C ABI:** [`n4m_metrics_pls_diagnostics_compute`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/metrics.h#L925). Use the linked public header for the exact signature, configuration, and result handles.

[See the PLS diagnostics examples](diagnostics_pls_diagnostics.md#api-surface).

:::{card} Reference calculation
R mdatools 0.15.0 provides T² and Q. It has no DModX output. An analytic calibration example checks DModX.
:::

### Benchmarks

_This source page has no benchmark results. Qualified documentation builds add the recorded scenarios here._

---

_See also_: [benchmark overview](../benchmarks/overview.md) · [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)