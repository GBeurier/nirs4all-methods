# `rosa` — ROSA (Response-Oriented Sequential Alternation)

_Group_: **Multi-block / cross-modal** · _Registry tolerance_: `1e-06`
 · _Parity reference_: **published reference, recorded draws** (multiblock::rosa(canonical=TRUE))

## Description

ROSA — Response-Oriented Sequential Alternation (§19)

> **Registry note** — Single-response qualification uses the canonical R algorithm. The NumPy control also covers separate centering for each response in multi-response fits.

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

The blocks are centred column-wise on the calibration rows and are neither scaled nor weighted; every response is centred by its own mean. Components are added one at a time. For component $a$ and each block $b$, with $\mathbf R$ the current response residual and $\mathbf X_b$ the block after the deflations so far, the candidate weight is $\mathbf w_b\propto\mathbf W_0\mathbf a$ with $\mathbf W_0=\mathbf X_b^\top\mathbf R$ and $\mathbf a$ the first canonical coefficient vector of the centred, undeflated $\mathbf X_b\mathbf W_0$ against $\mathbf R$ (the canonical PLS weight of `multiblock::rosa(canonical = TRUE)`, the default `weight_rule = "canonical"`); `weight_rule = "pls2"` takes the dominant left singular vector of $\mathbf W_0$ instead (`canonical = FALSE`), and the candidate score $\mathbf t_b=\mathbf X_b\mathbf w_b$ is orthogonalised against the scores already extracted. The block whose candidate maximises $\sum_j(\mathbf t_b^\top\mathbf r_j)^2/(\mathbf t_b^\top\mathbf t_b)$, the reduction of the residual sum of squares of Y, is selected (the lowest block index wins a tie). The response loading $\mathbf q=\mathbf R^\top\mathbf t/(\mathbf t^\top\mathbf t)$ is added to the fit, $\mathbf R$ is updated, and only the selected block is deflated by $\mathbf t$ with the loading $\mathbf p=\mathbf X_b^\top\mathbf t/(\mathbf t^\top\mathbf t)$; the package does not deflate the blocks, which gives the same scores because every candidate score is orthogonalised against the earlier ones. With one response both rules give the normalised $\mathbf X_b^\top\mathbf r$. The number of components is an input and is not cross-validated by the native fit. The maps of all components are accumulated into one affine predictor over the concatenated blocks, so held-out rows are centred with the calibration means, and the block selected for each component is returned as `selected_block_per_component`.

### Appropriate uses

Response-oriented sequential extraction across blocks when each component should be assigned to a contributing block.

### Limits and validation

Greedy block selection and block scaling can change the extraction order and the resulting interpretation. The blocks are not scaled, so a block with larger variance or more columns can win the selection unless the caller scales the blocks beforehand. The selection is made on the calibration fit, so the number of components must be validated on rows not used for fitting.

The comparison uses common centered responses. Stock multiblock 0.8.10 cycles distinct response means during centering.

### Implementation

`n4m_estimators_rosa_fit` (`fit_rosa` in `cpp/src/core/multiblock_extensions.cpp`; Python role `n4m.roles.ROSA`). Parameters: `n_components` (default 2) and `weight_rule`. The fit input `blocks` lists the ordered block widths, which sum to the number of columns. No block scaling or block weights are applied. Parameter `weight_rule` (`canonical`, default, or `pls2`; `n4m_estimators_rosa_fit_v2`, ABI 2.29). Singular vectors come from the one-sided Jacobi SVD. The result holds the coefficients over the concatenated blocks, the per-block coefficient rows `block_coefficients_<b>`, `x_mean`, `y_mean`, `selected_block_per_component` and the in-sample predictions.

### Sources and provenance

Current implementation: [cpp/src/core/multiblock_extensions.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/multiblock_extensions.cpp).

## Qualification

Primary reference: multiblock::rosa(canonical=TRUE) 0.8.10.
Common centered response columns, validation='none', weight_rule=canonical.

[Package source or manual](https://rdrr.io/cran/multiblock/man/rosa.html)

- Secondary: multiblock::rosa(canonical=FALSE) 0.8.10 (`equivalent-on-domain`). Common centered responses and native weight_rule=pls2.
  6/6 cells, max absolute 3.55e-15 and relative 2.33e-13.

- Secondary: multiblock::rosa with distinct response offsets 0.8.10 (`known-divergence`). The package cycles response means through each column during centering.
  2/2 outside budget; maximum absolute 3.15 and relative 0.452.

Common centered response columns, validation='none', weight_rule=canonical.
Held-out predictions.

Nine cells pass, maximum absolute 1.98e-12 and relative 2.83e-11. Stock inputs with distinct response means diverge by up to 3.15 absolute and 0.452 relative. Elementwise atol 1e-12 + rtol 1e-10.
`benchmarks/cross_binding/tests/test_model_references.py:test_adapter_matches_its_declared_status`


### API and bindings

**C ABI (ABI 2):** [`n4m_estimators_rosa_fit`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/estimators/multiblock.h#L92) · [`n4m_estimators_rosa_fit_v2`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/estimators/multiblock.h#L109). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`ROSA(*, n_components=2, weight_rule='canonical', preset='none')`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L4347).

```python
from n4m.roles import ROSA

model = ROSA()
model.fit(X_train, y_train, blocks=blocks)
predictions = model.predict(X_new)
```

Use one sample per row. Put the corresponding measured responses in y_train. List the number of columns in each block. Keep the same columns for new samples in X_new.

**R (source-verified):** [`n4m_rosa(n_components = 2L, weight_rule = "canonical", preset = "none")`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L1291).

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

**JavaScript / WASM (source-verified):** [`ROSA.fit(X_train, y_train, { blocks })`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L4729).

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

**Registry parity references** 📐

:::{card}
:class-card: external-refs

- 📐 **Primary** — multiblock::rosa(canonical=TRUE) (R, authors-code): Nine cells pass, maximum absolute 1.98e-12 and relative 2.83e-11. Stock inputs with distinct response means diverge by up to 3.15 absolute and 0.452 relative.. The native and published calls use the same calibration matrix.

- **Secondary** — multiblock::rosa(canonical=FALSE) (R) · `equivalent-on-domain` · registered comparison: Common centered responses and native weight_rule=pls2.

- **Secondary** — multiblock::rosa with distinct response offsets (R) · `known-divergence` · registered comparison: The package cycles response means through each column during centering.

- **Parity evidence** — Nine cells pass, maximum absolute 1.98e-12 and relative 2.83e-11. Stock inputs with distinct response means diverge by up to 3.15 absolute and 0.452 relative. Elementwise atol 1e-12 + rtol 1e-10. `benchmarks/cross_binding/tests/test_model_references.py:test_adapter_matches_its_declared_status`; protocol in [selector published references](../parity/selector_published_references.md). Timings and the per-case comparison are in the anchored campaign.

:::

### Benchmarks

_This source page has no benchmark results. Qualified documentation builds add the recorded scenarios here._

---

_See also_: [benchmark overview](../benchmarks/overview.md) · [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)