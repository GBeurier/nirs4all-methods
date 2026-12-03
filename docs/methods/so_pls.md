# `so_pls` — Sequential and Orthogonalised PLS (SO-PLS)

_Group_: **Multi-block / cross-modal** · _Registry tolerance_: `1e-06`

## Description

SO-PLS — Sequential & Orthogonalized multi-block PLS (§17)

> **Registry note** — R `multiblock::sopls 0.8.10` (Næs et al. 2011) canonical SO-PLS via fit$fitted at the full (k1,..,kB) slice. pls4all's NIPALS-based SO-PLS matches to ~1e-13.

_No tunable parameters declared at the binding level._

## Explanations

### Bibliographic source

Næs, T., Tomic, O., Mevik, B.-H. & Martens, H. (2011). *Path modelling by sequential PLS regression*. Journal of Chemometrics 25(1), 28–40. Verified primary link: [https://doi.org/10.1002/cem.1357](https://doi.org/10.1002/cem.1357).

### Mathematical principle

SO-PLS extends MB-PLS by sequentially processing blocks in a user-specified order, orthogonalising each subsequent block against the scores extracted from the previous ones. Concretely: fit PLS on block 1, extract scores $\mathbf{T}_1$; orthogonalise block 2 to $\mathbf{T}_1$, fit PLS on the residual; and so on.

This makes each block's contribution **additive and interpretable** — the unique variance in block $b$ that is predictive of $y$ given everything in blocks $1, \ldots, b-1$. Compared to MB-PLS (which fits all blocks simultaneously), SO-PLS encodes a domain hypothesis about which block is causally upstream of which.

Tuning: a per-block $k_b$ (number of components) plus the block order. The order matters; permuting blocks changes the attribution. Cross-validating the per-block $k_b$ is the standard procedure.

### Appropriate uses

Sequential modelling of ordered data blocks after orthogonalizing each new block against previous block scores.

### Limits and validation

Results depend on block order and component allocation; validation must repeat the complete sequential procedure.

### Implementation

`n4m_estimators_so_pls_fit` — requires `n_components_per_block` and `block_sizes`. Reference: CRAN `multiblock 0.8.10`.

### Sources and provenance

Current implementation: [cpp/src/core/extra_pls.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/extra_pls.cpp).


### API and bindings

**C ABI (ABI 2):** [`n4m_estimators_so_pls_fit`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/estimators/multiblock.h#L54). Use the linked public header for the exact signature, configuration, and result handles.

**Python:** no current AST-verified public `n4m` re-export was found for this method. The linked C ABI above is the documented surface in this checkout.

**R (source-verified):** [`so_pls_fit(X, Y, block_sizes, n_components_per_block)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/methods_extra.R).

The source signature has additional required inputs, so no example call is fabricated.

**MATLAB / Octave (source-verified):** [`so_pls(X, Y, n_components_per_block, block_sizes)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/so_pls.m).

The source signature has additional required inputs, so no example call is fabricated.

**Registry parity references** 📐

:::{card}
:class-card: external-refs

- 📐 **`ref.r_multiblock`** (R · r) — `multiblock` 0.8.10 · strict (rmse_rel ≤ 1e-06) — R `multiblock::sopls 0.8.10` (Næs et al. 2011) canonical SO-PLS — in-sample fitted values via fit$fitted at the full (k1,..,kB) slice match pls4all's canonical NIPALS SO-PLS to ~1e-15 in centered space.

:::

### Benchmarks

_This source page has no benchmark results. Qualified documentation builds add the recorded scenarios here._

---

_See also_: [benchmark overview](../benchmarks/overview.md) · [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)