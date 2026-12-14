# `ecr` — ECR — Elastic Component Regression

_Group_: **Calibration transfer** · _Registry tolerance_: `1e-10`
 · _Parity reference_: **published reference, recorded draws** (libPLS::ecr + ecrpred)

## Description

Elastic Component Regression

> **Registry note** — Stock libPLS ecr and ecrpred, without scaling, in GNU Octave.

### Parameters

| Name | Type | Default | Notes |
|------|------|---------|-------|
| `n_components` | `int` | `2` | Number of latent components extracted (k). |
| `alpha` | `double` | `0.5` | Elastic-net mixing weight (0 = pure L2, 1 = pure L1) applied to the PLS coefficient path. |
| `eigenvector_stop` | `enum` | `certified` | Choices: certified, relative_change |
| `X` | `—` | `required` | current public binding signature |
| `y` | `—` | `required` | current public binding signature |

### Presets

`preset="<id>"` applies the values below. Fixed values are the package's conventions; an explicit other value is refused. Defaults are package argument defaults that an explicit value overrides. An explicit value equal to the catalog default counts as unset under a preset; use `preset="none"` to run with explicit options only.

| Preset | Reference | Fixed | Defaults |
|---|---|---|---|
| `libpls_1_95` | libPLS 1.95 ecr (powermethod relative eigenvector change) | `eigenvector_stop=relative_change` | — |

## Explanations

### Bibliographic source

Li, H.-D., Liang, Y.-Z. & Xu, Q.-S. (2010). *Uncover the path from PCR to PLS via elastic component regression*. Chemometrics and Intelligent Laboratory Systems 104(2), 341--346. DOI [10.1016/j.chemolab.2010.08.003](https://doi.org/10.1016/j.chemolab.2010.08.003).

### Mathematical principle

For each component the implementation forms $\mathbf H=(1-\alpha)\mathbf X^T\mathbf X+\alpha(\mathbf X^T\mathbf Y)(\mathbf X^T\mathbf Y)^T$, takes its dominant eigenvector, computes the corresponding scores and loadings, and sequentially deflates X and Y. alpha therefore interpolates the implemented variance and squared-covariance criteria.

### Appropriate uses

Supervised dimension reduction that explicitly blends X variance and X--Y covariance before regression.

### Limits and validation

alpha changes the eigensystem and must be validated; endpoint interpretations assume the implemented scaling and sequential deflation.

### Implementation

The earlier scalar formula mixing $w^TX^TXw$ with $w^TX^TY$ was dimensionally incomplete for multivariate Y. The matrix H above is the authoritative implemented criterion.

### Sources and provenance

Current implementation: [cpp/src/core/ecr.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/ecr.cpp).

## Qualification

Primary reference: libPLS::ecr + ecrpred 1.95.
Centered PLS1 with preset=libpls_1_95. Map n_components to A and pass alpha unchanged.

[Package source or manual](https://www.libpls.net/)

Centered PLS1 with preset=libpls_1_95. Map n_components to A and pass alpha unchanged. The power iteration stops at relative change 1e-10.
Held-out predictions.

Predictions for alpha=0, 0.5 and 1. Elementwise atol 1e-12 + rtol 1e-10.
`benchmarks/cross_binding/tests/test_model_references.py:test_adapter_matches_its_declared_status`


### API and bindings

**C ABI (ABI 2):** [`n4m_estimators_ecr_fit`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/estimators/regression.h#L417). Use the linked public header for the exact signature, configuration, and result handles.

**Python (verified public re-export):**

```python
from n4m.estimators.regression.latent import ecr
result = ecr(X, y)
```

Source signature: `ecr(X, y, *, alpha: float = 0.5, n_components: int = 2)` ([`n4m/_impl/native.py`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/_impl/native.py#L8888)).

**R (source-verified):** [`ecr(formula, data, ncomp = 2L, alpha = 0.5, na.action = stats::na.omit)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/sklearn_extra.R).

The source signature has additional required inputs, so no example call is fabricated.

**MATLAB / Octave (source-verified):** [`ecr(X, Y, n_components, alpha)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/ecr.m).

The source signature has additional required inputs, so no example call is fabricated.

**Registry parity references** 📐

:::{card}
:class-card: external-refs

- 📐 **Primary** — libPLS::ecr + ecrpred (GNU Octave, authors-code): The relative eigenvector change criterion of libPLS powermethod.m gives maximum absolute error 2.67e-15 on three synthetic and one sampled reflectance case.. The native and published calls use the same calibration matrix.

- **Parity evidence** — Predictions for alpha=0, 0.5 and 1. Elementwise atol 1e-12 + rtol 1e-10. `benchmarks/cross_binding/tests/test_model_references.py:test_adapter_matches_its_declared_status`; protocol in [selector published references](../parity/selector_published_references.md). Timings and the per-case comparison are in the anchored campaign.

:::

### Benchmarks

_This source page has no benchmark results. Qualified documentation builds add the recorded scenarios here._

---

_See also_: [benchmark overview](../benchmarks/overview.md) · [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)