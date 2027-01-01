# `on_pls` — OnPLS (Orthogonal N-block PLS)

_Group_: **Multi-block / cross-modal** · _Registry tolerance_: `1e-10`
 · _Parity reference_: **published reference** (OnPLS.estimators.OnPLS (upstream))

## Description

Extract joint latent scores from aligned spectral blocks after filtering block-specific variation.

### Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `n_joint` | `int` | `1` | Requested joint score count for each centred block. Minimum `1`. |
| `n_unique_per_block` | `int_array` (required) | `—` | Maximum number of unique components to remove in each block. Minimum `0`. |
| `joint_basis` | `enum` | `"all_blocks"` | `all_blocks` takes the leading left singular vectors of the concatenated loadings. `first_block` takes the first columns of that matrix instead. Values are `all_blocks`, `first_block`. |
| `preset` | `enum` | `"none"` | `onpls_0_0_1` selects `first_block` to reproduce OnPLS 0.0.1. Values are `none`, `onpls_0_0_1`. |

### Presets

`preset="<id>"` applies the values below. Fixed values are the package's conventions; an explicit other value is refused. Defaults are package argument defaults that an explicit value overrides. An explicit value equal to the catalog default counts as unset under a preset; use `preset="none"` to run with explicit options only.

| Preset | Reference | Fixed | Defaults |
|---|---|---|---|
| `onpls_0_0_1` | OnPLS 0.0.1, commit 4ba52aa. It computes the SVD of the concatenated loadings but keeps the columns of the first other block, so its result depends on the order of three blocks or more. | `joint_basis=first_block` | — |

## Explanations

### Bibliographic source

Löfstedt, T. & Trygg, J. (2011). *OnPLS — a novel multiblock method for the modelling of predictive and orthogonal variation*. Journal of Chemometrics 25(8), 441–455. [https://doi.org/10.1002/cem.1388](https://doi.org/10.1002/cem.1388).

### Mathematical principle

Centre each block on the calibration rows. Estimate a joint loading basis for each block from its pairwise cross-products with the other blocks. Use that basis to estimate and remove block-specific components, then extract joint scores by multiblock latent component analysis. This is an unsupervised transformer. It takes no response and returns joint scores grouped by block.

For centred blocks $X_i,X_j$, use the leading right singular vectors of $X_j^\top X_i$ as candidate joint loadings for block $i$. Concatenate them across the other blocks. The leading left singular vectors of this matrix form $W_i$ by default. During unique filtering, form $T_i=X_iW_i$ and $E_i=X_i-T_iW_i^\top$. Use the leading direction from $T_i^\top E_i$ to estimate a unique score $t_{io}$ and loading $p_{io}$, then deflate $X_i$ by $t_{io}p_{io}^\top$. Extract joint components from the resulting blocks together, deflating each block by its joint score and loading after every retained component.

### Appropriate uses

Extract joint latent scores from aligned spectral blocks after filtering block-specific variation.

Use aligned measurements of the same specimens to separate variation shared by all blocks from variation unique to each block. This fit does not estimate components shared only by a subset of blocks.

### Limits and validation

The default joint subspace is independent of block order. With three or more blocks the preset can give different results when blocks are reordered. Signs and bases within tied subspaces can vary.

### Implementation

The joint basis and the removal of unique components are computed in `cpp/src/core/multiblock_extensions.cpp`.

For comparison with the Python package [OnPLS 0.0.1](https://github.com/tomlof/OnPLS) (commit 4ba52aa), use `preset="onpls_0_0_1"`. Its absolute stopping threshold can stop the fit earlier on small values.

### Sources and provenance

Current implementation: [cpp/src/core/multiblock_extensions.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/multiblock_extensions.cpp).

## Qualification

Comparison with [OnPLS.estimators.OnPLS (upstream) 0.0.1+4ba52aa183eeadecd83edc4f56deb24a3d24d61e](https://github.com/tomlof/OnPLS/tree/4ba52aa183eeadecd83edc4f56deb24a3d24d61e).


### API and bindings

**C ABI:** [`n4m_estimators_on_pls_fit`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/estimators/multiblock.h#L70). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`OnPLS(*, n_joint=1, n_unique_per_block=None, joint_basis='all_blocks', preset='none')`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L4500).

```python
from n4m.roles import OnPLS

model = OnPLS(n_unique_per_block=[1] * len(blocks))
model.fit(X_train, blocks=blocks)
transformed = model.transform(X_new)
```

Use one sample per row. List the number of columns in each block. Keep the same columns for new samples in X_new.

**R (source-verified):** [`n4m_on_pls(n_joint = 1L, n_unique_per_block = NULL, joint_basis = "all_blocks", preset = "none")`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L1317).

```r
library(n4m)
spec <- n4m_on_pls(n_unique_per_block = n_unique_per_block)
fit <- n4m_estimator_fit(spec, X_train, blocks = block_sizes)
transformed <- n4m_estimator_transform(fit, X_new)
```

Use training and new spectra with the same columns in the same order. Give the number of columns in each block. Specify a unique component count for each block.

**MATLAB / Octave (source-verified):** [`n4m.RolePipeline(steps, featureNames, options)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/RolePipeline.m).

```matlab
addpath('bindings/matlab');
step = struct('method_id', 'models.multiblock.on_pls');
step.params = struct('n_unique_per_block', n_unique_per_block);
model = n4m.RolePipeline({step});
model.fit(X_train, [], struct('block_sizes', block_sizes));
transformed = model.transform(X_new);
model.close();
```

Use training and new spectra with the same columns in the same order. Give the number of columns in each block. Specify a unique component count for each block.

**JavaScript / WASM (source-verified):** [`OnPLS.fit(X_train, undefined, { blocks })`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L4840).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const model = new n4m.OnPLS({ n_unique_per_block: blocks.map(() => 1) });
let transformed;
try {
  model.fit(X_train, undefined, { blocks });
  transformed = model.transform(X_new);
} finally {
  model.dispose();
}
```

Use matrices with rows, cols and a row-major Float64Array named data. Use one sample per row. List the number of columns in each block. Keep the same columns for new samples in X_new.

**Rust (source-verified):** [`n4m::roles::Estimator::new`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/rust/n4m/src/roles.rs).

```rust
use n4m::Context;
use n4m::roles::{Estimator, FitInputs, Params};

let ctx = Context::new()?;
let id = "models.multiblock.on_pls";
let inputs = FitInputs::new(x).blocks(&block_sizes);
let mut params = Params::new(&ctx, id)?;
params.set_int_array("n_unique_per_block", &vec![1; block_sizes.len()])?;
let mut model = Estimator::new(&ctx, id, Some(&params))?;
model.fit(&ctx, &inputs)?;
let transformed = model.transform(&ctx, x_new)?;
```

Represent matrices with n4m::MatrixRef. x contains one sample per row. List the column counts of successive blocks in block_sizes. Keep the same column order for new samples in x_new.

### Benchmarks

_This source page has no benchmark results. Qualified documentation builds add the recorded scenarios here._

---

_See also_: [benchmark overview](../benchmarks/overview.md) · [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)