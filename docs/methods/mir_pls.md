# `mir_pls` — MIR-PLS inverse-regression variant

_Group_: **Multi-block / cross-modal** · _Registry tolerance_: `1e-10`
 · **Original Methods operation**

## Description

MIR-PLS — Inverse-regression PLS (§13)

### Parameters

| Name | Type | Default | Notes |
|------|------|---------|-------|
| `n_components` | `int` | `4` | registry benchmark cell value |

## Explanations

### Bibliographic source

Implementation-specific inverse-regression construction; no canonical paper is claimed.

### Mathematical principle

This routine fits a SIMPLS mapping from Y to X and then converts that map into a predictor from X to Y with the regularized right pseudoinverse $\mathbf A^T(\mathbf A\mathbf A^T+10^{-6}\mathbf I)^{-1}$. The name does not denote a fixed mid-infrared absorbance transform or OSC procedure.

### Appropriate uses

Experimental inverse-regression calibration in which a SIMPLS map from Y to X is algebraically inverted.

### Limits and validation

This is an implementation-specific regularized pseudoinverse, not a standard mid-infrared preprocessing method or canonical MIR-PLS algorithm.

### Implementation

The pseudoinverse regularizer is fixed at $10^{-6}$. Treat this as a compact library-specific variant and validate it directly rather than attributing properties of unrelated MIR or OSC algorithms.

### Sources and provenance

Current implementation: [cpp/src/core/extra_pls.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/extra_pls.cpp).

## Qualification

original (no external reference). No published implementation of this reverse PLS and regularized inverse profile was verified. The one-component calibration checks the slope 2 / (4 + 1e-6) on separate queries in bindings/python/tests/test_catalog_analytic_profiles.py::test_mir_pls_inverts_one_dimensional_calibration_with_regularization.

Four scalar training pairs and separate evaluation inputs, with one component.
Closed-form regularized inverse slope 2/(4+1e-6) around the calibration means.

The native witness checks the stated analytic or limiting prediction through the public binding.
`bindings/python/tests/test_catalog_analytic_profiles.py:test_mir_pls_inverts_one_dimensional_calibration_with_regularization`


### API and bindings

**C ABI (ABI 2):** [`n4m_estimators_mir_pls_fit`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/estimators/multiblock.h#L128). Use the linked public header for the exact signature, configuration, and result handles.

**Python:** no current AST-verified public `n4m` re-export was found for this method. The linked C ABI above is the documented surface in this checkout.

**R (source-verified):** [`mir_pls(formula, data, ncomp = 2L, na.action = stats::na.omit)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/sklearn_methods.R).

The source signature has additional required inputs, so no example call is fabricated.

**MATLAB / Octave (source-verified):** [`mir_pls(X, Y, n_components)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/mir_pls.m).

The source signature has additional required inputs, so no example call is fabricated.

**Registry parity references** 📐

:::{card}
:class-card: external-refs

- **Original Methods operation**. The qualification protocol below records its analytic tests.

:::

### Benchmarks

_This source page has no benchmark results. Qualified documentation builds add the recorded scenarios here._

---

_See also_: [benchmark overview](../benchmarks/overview.md) · [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)