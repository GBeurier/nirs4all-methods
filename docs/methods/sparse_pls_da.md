# `sparse_pls_da` — Sparse PLS-DA (Lê Cao 2008)

_Group_: **Sparse** · _Registry tolerance_: `1e-08`

## Description

Sparse PLS-DA (§7)

> **Registry note** — With its default head, R `spls::splsda` fits an LDA classifier on sparse PLS scores. n4m selects the class with the largest fitted dummy-response score. [R spls manual](https://cran.r-project.org/web/packages/spls/refman/spls.html#splsda)

### Parameters

| Name | Type | Default | Notes |
|------|------|---------|-------|
| `n_components` | `int` | `4` | registry benchmark cell value |
| `sparsity_lambda` | `float` | `0.05` | registry benchmark cell value |
| `n_classes` | `int` | `3` | registry benchmark cell value |

## Explanations

### Bibliographic source

Lê Cao, K.-A., Rossouw, D., Robert-Granié, C. & Besse, P. (2008). *A sparse PLS for variable selection when integrating omics data*. Statistical Applications in Genetics and Molecular Biology 7(1). Verified primary link: [https://doi.org/10.2202/1544-6115.1390](https://doi.org/10.2202/1544-6115.1390).

### Mathematical principle

Class labels are encoded as one-hot response columns and a sparse PLS regression model produces one score per class. Prediction selects the largest score and writes a one-hot class vector. This supplies a discriminant rule but does not normalize the scores into probabilities.

### Appropriate uses

Sparse multiclass discrimination with one-hot responses and an interpretable wavelength subset.

### Limits and validation

The predicted class comes from the largest fitted dummy-response score. The
decision scores are uncalibrated.

An additional direct comparison used R 4.3.3 and `spls` 2.3-2 with SIMPLS,
two components, `eta = 0.25`, and the same argmax rule. The R run was repeated
on the archived calibration and held-out rows. On the 44 × 28 and 63 × 12
designs, every predicted class matched the portable C++. The maximum absolute
decision-score differences were `6.62e-3` and `3.44e-3`, respectively, above
the `1e-8` tolerance. The R row is a comparison of the declared class labels.
The native C++ implementation remains the basis for numeric score conformance.

### Implementation

The C result wrapper performs argmax over class scores and emits zero/one entries. Probability calibration, softmax conversion, and rejection thresholds are not part of this method.

### Sources and provenance

Current implementation: [cpp/src/c_api/c_api_method_result.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/c_api/c_api_method_result.cpp).


### API and bindings

**C ABI (ABI 2):** [`n4m_estimators_sparse_pls_da_fit`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/estimators/classification.h#L21). Use the linked public header for the exact signature, configuration, and result handles.

**Python:** no current AST-verified public `n4m` re-export was found for this method. The linked C ABI above is the documented surface in this checkout.

**R (source-verified):** [`sparse_pls_da_fit(X, y_labels, n_components, sparsity_lambda = 0.05)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/methods_extra.R).

The source signature has additional required inputs, so no example call is fabricated.

**MATLAB / Octave (source-verified):** [`sparse_pls_da(X, y_labels, n_components, sparsity_lambda)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/sparse_pls_da.m).

The source signature has additional required inputs, so no example call is fabricated.

**Registry parity references** 📐

:::{card}
:class-card: external-refs

- 📐 **`ref.python_chun_keles_splsda`** (python · python) — `chun_keles_splsda` 1.0 · strict (rmse_rel ≤ 1e-08) — Sparse SIMPLS (Chun & Keles 2010) on dummy-coded class labels, followed by argmax over decision scores. Mirrors pls4all's `n4m_estimators_sparse_pls_da_fit` (default, cfg.sparse_simpls_legacy = 0) bit-for-bit.

- 📐 **`ref.r_spls`** (R · r) — `spls` 2.3.2 · diagnostic comparison — R `spls::splsda` (Chun & Keles) fits an LDA classifier on sparse scores. The reported difference compares one-hot class labels.

:::

### Benchmarks

_This source page has no benchmark results. Qualified documentation builds add the recorded scenarios here._

---

_See also_: [benchmark overview](../benchmarks/overview.md) · [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)
