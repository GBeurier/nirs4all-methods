# `on_pls` — OnPLS (Orthogonal N-block PLS)

_Group_: **Multi-block / cross-modal** · _Registry tolerance_: `1e-06`

## Description

OnPLS — Orthogonal multi-block decomposition (§18)

> **Registry note** — Python `OnPLS` (tomlof/OnPLS, vendored in bindings/python/vendor/OnPLS). Canonical Löfstedt & Trygg 2011. Both impls predict the joint-component reconstruction of block 0.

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

- 📐 **`ref.python_onpls`** (python · python) — `OnPLS` 0.0.1 · strict (rmse_rel ≤ 1e-06) — Vendored Python `OnPLS` (Löfstedt & Trygg 2011), with NumPy compatibility fixes. Both implementations return the joint-component reconstruction X̂_0.

:::

### Benchmarks

_This source page has no benchmark results. Qualified documentation builds add the recorded scenarios here._

---

_See also_: [benchmark overview](../benchmarks/overview.md) · [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)