# `rosa` — ROSA (Response-Oriented Sequential Alternation)

_Group_: **Multi-block / cross-modal** · _Registry tolerance_: `1e-06`
 · _Parity reference_: **published reference** (multiblock::rosa(canonical=TRUE))

## Description

Build a multiblock calibration by choosing one candidate block direction at each step.

### Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `n_components` | `int` | `2` | Number of latent components extracted (k). Minimum `1`. |
| `weight_rule` | `enum` | `"canonical"` | Rule for constructing a candidate component direction within each block. Values are `canonical`, `pls2`. |
| `preset` | `enum` | `"none"` | The multiblock_0_8_10 preset recycles the response means in column-major order during calibration. Values are `none`, `multiblock_0_8_10`. |

### Presets

`preset="<id>"` applies the values below. Fixed values are the package's conventions; an explicit other value is refused. Defaults are package argument defaults that an explicit value overrides. An explicit value equal to the catalog default counts as unset under a preset; use `preset="none"` to run with explicit options only.

| Preset | Reference | Fixed | Defaults |
|---|---|---|---|
| `multiblock_0_8_10` | multiblock 0.8.10 rosa.fit repeats response means in column-major order | `response_means=recycled` | — |

## Explanations

### Bibliographic source

Liland, K. H., Næs, T. & Indahl, U. G. (2016). *ROSA—a fast extension of partial least squares regression for multiblock data analysis*. Journal of Chemometrics 30(11), 651–662. DOI [10.1002/cem.2824](https://doi.org/10.1002/cem.2824). Reference package: Liland, K. H. (2025). *multiblock: Multiblock Data Fusion in Statistics and Machine Learning*. R package version 0.8.10, <https://CRAN.R-project.org/package=multiblock>. Canonical weights for several responses: Indahl, U. G., Liland, K. H. & Næs, T. (2009). *Canonical partial least squares—a unified PLS approach to classification and regression problems*. Journal of Chemometrics 23(9), 495–504. DOI [10.1002/cem.1243](https://doi.org/10.1002/cem.1243). The article records were checked against Crossref; the package citation is the output of R `citation("multiblock")`.

### Mathematical principle

The blocks are centred column-wise on the calibration rows and are neither scaled nor weighted; every response is centred by its own mean.

Components are added one at a time.

The block whose candidate maximises $\sum_j(\mathbf t_b^\top\mathbf r_j)^2/(\mathbf t_b^\top\mathbf t_b)$, the reduction of the residual sum of squares of Y, is selected (the lowest block index wins a tie).

The response loading $\mathbf q=\mathbf R^\top\mathbf t/(\mathbf t^\top\mathbf t)$ is added to the fit, $\mathbf R$ is updated, and only the selected block is deflated by $\mathbf t$ with the loading $\mathbf p=\mathbf X_b^\top\mathbf t/(\mathbf t^\top\mathbf t)$; the package does not deflate the blocks, which gives the same scores because every candidate score is orthogonalised against the earlier ones.

With one response both rules give the normalised $\mathbf X_b^\top\mathbf r$.

The number of components is an input and is not cross-validated by the native fit.

The maps of all components are accumulated into one affine predictor over the concatenated blocks, so held-out rows are centred with the calibration means, and the block selected for each component is returned as `selected_block_per_component`.

At step $a$, form a candidate covariance direction from each current block residual $X_b^{(a)}$ and the current response residual. Select the most explanatory score, then deflate for the next step. The superscript distinguishes deflated blocks from the original calibration inputs.

### Appropriate uses

Build a multiblock calibration by choosing one candidate block direction at each step.

Response-oriented sequential extraction across blocks when each component should be assigned to a contributing block.

Greedy block selection and block scaling can change the extraction order and the resulting interpretation. The blocks are not scaled, so a block with larger variance or more columns can win the selection unless the caller scales the blocks beforehand. The selection is made on the calibration fit, so the number of components must be validated on rows not used for fitting.

### Limits and validation

The comparison with R multiblock 0.8.10 uses response columns with a common mean. Predictions can differ when the means differ.

### Implementation

Supply block widths in column order. Their sum must equal the total number of columns. The fit applies no block scaling. It returns regression coefficients, means, the block chosen at each component and fitted responses.

For the canonical rule, use `rosa(canonical=TRUE, validation="none")` in R multiblock 0.8.10.

### Sources and provenance

Current implementation: [cpp/src/core/multiblock_extensions.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/multiblock_extensions.cpp).

## Qualification

Comparison with [multiblock::rosa(canonical=TRUE) 0.8.10](https://rdrr.io/cran/multiblock/man/rosa.html).


### API and bindings

**C ABI:** [`n4m_estimators_rosa_fit`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/estimators/multiblock.h#L92) · [`n4m_estimators_rosa_fit_v2`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/estimators/multiblock.h#L109). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`ROSA(*, n_components=2, weight_rule='canonical', preset='none')`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L4609).

```python
from n4m.roles import ROSA

model = ROSA()
model.fit(X_train, y_train, blocks=blocks)
predictions = model.predict(X_new)
```

Use one sample per row. Put the corresponding measured responses in y_train. List the number of columns in each block. Keep the same columns for new samples in X_new.

**R (source-verified):** [`n4m_rosa(n_components = 2L, weight_rule = "canonical", preset = "none")`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L1343).

```r
library(n4m)
spec <- n4m_rosa()
fit <- n4m_estimator_fit(spec, X_train, y = y_train, blocks = block_sizes)
predictions <- predict(fit, X_new)
```

Use training and new spectra with the same columns in the same order. Match the response to the sample rows. Give the number of columns in each block.

**MATLAB / Octave (source-verified):** [`n4m.RolePipeline(steps, featureNames, options)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/RolePipeline.m).

```matlab
addpath('bindings/matlab');
step = struct('method_id', 'models.multiblock.rosa');
model = n4m.RolePipeline({step});
model.fit(X_train, y_train, struct('block_sizes', block_sizes));
predictions = model.predict(X_new);
model.close();
```

Use training and new spectra with the same columns in the same order. Match the response to the sample rows. Give the number of columns in each block.

**JavaScript / WASM (source-verified):** [`ROSA.fit(X_train, y_train, { blocks })`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L4946).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const model = new n4m.ROSA();
let predictions;
try {
  model.fit(X_train, y_train, { blocks });
  predictions = model.predict(X_new);
} finally {
  model.dispose();
}
```

Use matrices with rows, cols and a row-major Float64Array named data. Use one sample per row. Put the corresponding measured responses in y_train. List the number of columns in each block. Keep the same columns for new samples in X_new.

**Rust (source-verified):** [`n4m::roles::Estimator::new`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/rust/n4m/src/roles.rs).

```rust
use n4m::Context;
use n4m::roles::{Estimator, FitInputs};

let ctx = Context::new()?;
let id = "models.multiblock.rosa";
let inputs = FitInputs::new(x).y(y).blocks(&block_sizes);
let mut model = Estimator::new(&ctx, id, None)?;
model.fit(&ctx, &inputs)?;
let predictions = model.predict(&ctx, x_new)?;
```

Represent matrices with n4m::MatrixRef. x contains one sample per row. y holds the corresponding measured responses. List the column counts of successive blocks in block_sizes. Keep the same column order for new samples in x_new.

### Benchmarks

_This source page has no benchmark results. Qualified documentation builds add the recorded scenarios here._

---

_See also_: [benchmark overview](../benchmarks/overview.md) · [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)