# `on_pls` — OnPLS (Orthogonal N-block PLS)

_Group_: **Multi-block / cross-modal** · _Registry tolerance_: `1e-10`
 · [Qualification](#qualification)

## Description

OnPLS — Orthogonal multi-block decomposition (§18)

> **Registry note** — Untouched upstream OnPLS block-zero reconstruction on common centered calibration inputs.

_No tunable parameters declared at the binding level._

## Explanations

### Bibliographic source

Löfstedt, T. & Trygg, J. (2011). *OnPLS — a novel multiblock method for the modelling of predictive and orthogonal variation*. Journal of Chemometrics 25(8), 441–455. Verified primary link: [https://doi.org/10.1002/cem.1388](https://doi.org/10.1002/cem.1388).

### Mathematical principle

OnPLS generalises OPLS to multiple blocks: it decomposes the joint structure into a globally predictive component shared by all blocks plus block-unique orthogonal components per block. This separates 'integrated' biology / chemistry information from block-specific noise.

The procedure iteratively refines a joint component by alternating projections and orthogonalisations across blocks. Compared to SO-PLS — which is asymmetric in block order — OnPLS is **symmetric**: no causal directionality is implied between blocks. This is the right choice when blocks are observation modalities of the same underlying process (e.g. transcriptomics + metabolomics + proteomics on the same biological samples).

The CRAN `OnPLS` package was archived in 2024 so the Python implementation is vendored at `bindings/python/vendor/OnPLS/` to remove the dependency.

### Appropriate uses

Multi-block exploratory modelling that separates globally joint, locally joint, and unique variation.

### Limits and validation

Component interpretation is sensitive to block scaling and rank choices; predictive claims require external validation.

### Implementation

`n4m_estimators_on_pls_fit` — requires `n_joint`, `n_unique_per_block`, `block_sizes`. The CRAN OnPLS package is archived; pls4all carries an in-tree vendored port for the parity reference.

### Sources and provenance

Current implementation: [cpp/src/core/extra_pls.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/extra_pls.cpp).

## Qualification

Primary reference: OnPLS.estimators.OnPLS (upstream) 0.0.1+4ba52aa183eeadecd83edc4f56deb24a3d24d61e.
Common column-centered calibration blocks. Map the off-diagonal pred_comp to n_joint and orth_comp to n_unique_per_block; eps=1e-14 and max_iter=1000. Tested with NumPy 1.26.4.

[Package source or manual](https://github.com/tomlof/OnPLS/tree/4ba52aa183eeadecd83edc4f56deb24a3d24d61e)

Common column-centered calibration blocks. Map the off-diagonal pred_comp to n_joint and orth_comp to n_unique_per_block; eps=1e-14 and max_iter=1000. Tested with NumPy 1.26.4.
Direct block-zero calibration reconstruction from predict(blocks)[0].

Three cells pass, maximum absolute 8.78e-14 and relative 1.13e-11. Elementwise atol 1e-12 + rtol 1e-10.
`benchmarks/cross_binding/tests/test_model_references.py:test_adapter_matches_its_declared_status`


### API and bindings

**C ABI (ABI 2):** [`n4m_estimators_on_pls_fit`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/estimators/multiblock.h#L70). Use the linked public header for the exact signature, configuration, and result handles.

**Python:** no current AST-verified public `n4m` re-export was found for this method. The linked C ABI above is the documented surface in this checkout.

**R (source-verified):** [`on_pls_fit(X, Y, n_joint, n_unique_per_block, block_sizes)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/methods_extra.R).

The source signature has additional required inputs, so no example call is fabricated.

**MATLAB / Octave (source-verified):** [`on_pls(X, Y, n_joint, n_unique_per_block, block_sizes)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/on_pls.m).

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