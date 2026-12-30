# `on_pls` — OnPLS (Orthogonal N-block PLS)

_Group_: **Multi-block / cross-modal** · _Registry tolerance_: `1e-10`
 · [Qualification](#qualification)

## Description

OnPLS — Orthogonal multi-block decomposition (§18)

> **Registry note** — Upstream OnPLS block-zero reconstruction after common scaling of centered inputs to total sum of squares 50000.

### Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `n_joint` | `int` | `1` | Requested joint score count for each centred block. Minimum `1`. |
| `n_unique_per_block` | `int_array` (required) | `—` | Maximum number of unique components to remove in each block. Minimum `0`. |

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
Center the calibration columns. For upstream OnPLS, scale all blocks by one factor to a combined sum of squares of 50000 and restore the original units after prediction. This maps its absolute nPLS stopping threshold of 5e-8 to a relative threshold of 1e-12. Set off-diagonal pred_comp to n_joint and orth_comp to n_unique_per_block, with eps=1e-14 and max_iter=1000. Tested with NumPy 1.26.4.

[Package source or manual](https://github.com/tomlof/OnPLS/tree/4ba52aa183eeadecd83edc4f56deb24a3d24d61e)

Center the calibration columns. For upstream OnPLS, scale all blocks by one factor to a combined sum of squares of 50000 and restore the original units after prediction. This maps its absolute nPLS stopping threshold of 5e-8 to a relative threshold of 1e-12. Set off-diagonal pred_comp to n_joint and orth_comp to n_unique_per_block, with eps=1e-14 and max_iter=1000. Tested with NumPy 1.26.4.
Direct block-zero calibration reconstruction from predict(blocks)[0].

Three cells pass with maximum absolute error 6.56e-15 and maximum relative error 9.10e-13. Elementwise atol 1e-12 + rtol 1e-10.
`benchmarks/cross_binding/tests/test_model_references.py:test_adapter_matches_its_declared_status`


### API and bindings

**C ABI (ABI 2):** [`n4m_estimators_on_pls_fit`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/estimators/multiblock.h#L70). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`OnPLS(*, n_joint=1, n_unique_per_block=None)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L4494).

```python
from n4m.roles import OnPLS

model = OnPLS(n_unique_per_block=[1] * len(blocks))
model.fit(X_train, blocks=blocks)
transformed = model.transform(X_new)
```

Use one sample per row. List the number of columns in each block. Keep the same columns for new samples in X_new.

**R (source-verified):** [`n4m_on_pls(n_joint = 1L, n_unique_per_block = NULL)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L1317).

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

**JavaScript / WASM (source-verified):** [`OnPLS.fit(X_train, undefined, { blocks })`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L4836).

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

**Registry parity references** 📐

:::{card}
:class-card: external-refs

- Qualification is declared in the method's qualification section.

:::

### Benchmarks

_This source page has no benchmark results. Qualified documentation builds add the recorded scenarios here._

---

_See also_: [benchmark overview](../benchmarks/overview.md) · [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)