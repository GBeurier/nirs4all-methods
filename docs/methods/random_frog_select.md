# `random_frog_select` — Random Frog

_Group_: **Variable selector** · _Registry tolerance_: `0.0`
 · _Parity reference_: **published reference, recorded draws** (libPLS 1.95 randomfrog_pls)

## Description

Random Frog selection

### Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `top_k` | `int` (required) | `—` | Number of features to retain. Minimum `1`. |
| `n_components` | `int` | `10` | Number of latent components extracted (k). Minimum `1`. |
| `pretreatment` | `enum` | `"center"` | Center or autoscale the calibration block. Values are `center`, `autoscaling`. |
| `n_iterations` | `int` | `10000` | Number of selection iterations or Monte-Carlo passes. Minimum `1`. |
| `initial_size` | `int` | `2` | Starting subset size for the random-frog chain. Minimum `1`. |
| `seed` | `int` | `0` | Seed that makes random draws reproducible. Minimum `0`. |
| `procedure` | `enum` | `"rmsecv_chain"` | Optimize RMSECV across components or compare mean fold MSE at fixed component count. Values are `rmsecv_chain`, `mse_chain`. |
| `variance_factor` | `double` | `0.3` | Gaussian proposal standard deviation divided by the current subset size. Minimum `0`. |
| `subset_expansion_factor` | `int` | `3` | Scale the increase in candidate size before ranking the expanded set. Minimum `1`. |
| `acceptance_factor` | `double` | `0.1` | Multiplier applied to the error ratio when the proposal scores worse. Minimum `0`. Maximum `1`. |
| `cv` | `int` | `3` | Fold count for response-sorted RMSECV or contiguous mean fold MSE. Minimum `2`. |
| `preset` | `enum` | `"none"` | auswahl_0_9 uses the mean-fold-MSE chain with positional coefficients, autoscaling and five folds. Values are `none`, `auswahl_0_9`, `auswahl_0_9_center`. |

### Presets

`preset="<id>"` applies the values below. Fixed values are the package's conventions; an explicit other value is refused. Defaults are package argument defaults that an explicit value overrides. An explicit value equal to the catalog default counts as unset under a preset; use `preset="none"` to run with explicit options only.

| Preset | Reference | Fixed | Defaults |
|---|---|---|---|
| `auswahl_0_9` | auswahl 0.9.0 RandomFrog | `procedure=mse_chain`, `coefficient_order=position`, `cutoff_order=median_partition` | `pretreatment=autoscaling`, `cv=5` |
| `auswahl_0_9_center` | Centered PLS, auswahl 0.9.0 RandomFrog | `procedure=mse_chain`, `coefficient_order=position`, `cutoff_order=median_partition` | `cv=5` |

## Explanations

### Bibliographic source

Li, H., Xu, Q. & Liang, Y. (2012). *Random frog: an efficient reversible jump Markov chain Monte Carlo-like approach for variable selection with applications to gene selection and disease classification*. Analytica Chimica Acta 740, 20–26. Verified primary link: [https://doi.org/10.1016/j.aca.2012.06.031](https://doi.org/10.1016/j.aca.2012.06.031).

### Mathematical principle

The chain starts from `initial_size` random variables (at least 2). Each of the `n_iterations` steps draws a candidate size from a normal centred on the initial size (standard deviation 0.3 times it, at least 2 and at most p). A larger candidate adds random variables outside the current set, refits PLS on the union and keeps the variables of largest absolute coefficients; a smaller one keeps the largest coefficients of the current set. The candidate replaces the current set when its RMSECV (3 folds, rows sorted by y) is lower, otherwise with probability 0.1 RMSECV_current / RMSECV_candidate. Every variable of the resulting set is counted; the selection probability is the count over the iterations, and the selection is the `top_k` most probable variables.

### Appropriate uses

Estimating variable selection probabilities from a reversible-jump-like chain over PLS variable subsets.

### Limits and validation

Finite-chain probabilities depend on the chain length, initial size and draws; they are not Bayesian posterior probabilities, and top_k sets the subset size.

### Implementation

`cpp/src/core/random_frog_selection.cpp`, the reversible-jump chain of libPLS 1.95 `randomfrog_pls` with the regression-coefficient criterion; `top_k` is required. Primary reference: libPLS 1.95 `randomfrog_pls`, run in GNU Octave. The auswahl profile uses its own proposal chain and candidate-size policy. The native result is proven against the primary reference with its recorded random draws injected through the `draws` fit input: the selected variables and the exposed criteria agree within atol 1e-12 + rtol 1e-10 ([selector published references](../parity/selector_published_references.md)).

### Sources and provenance

Current implementation: [cpp/src/core/random_frog_selection.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/random_frog_selection.cpp).


### API and bindings

**C ABI (ABI 2):** [`n4m_feature_selection_random_frog_select_v2`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/feature_selection.h#L186) · [`n4m_feature_selection_random_frog_select`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/feature_selection.h#L658). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`RandomFrog(*, top_k=None, n_components=10, pretreatment='center', n_iterations=10000, initial_size=2, seed=0, procedure='rmsecv_chain', variance_factor=0.3, subset_expansion_factor=3, acceptance_factor=0.1, cv=3, preset='none')`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L8353).

```python
from n4m.roles import RandomFrog

model = RandomFrog(top_k=4)
model.fit(X_train, y_train)
selected = model.transform(X_new)
```

Use one sample per row. Put the corresponding measured responses in y_train. Keep the same columns for new samples in X_new.

**R (source-verified):** [`n4m_random_frog(top_k = NULL, n_components = 10L, pretreatment = "center", n_iterations = 10000L, initial_size = 2L, seed = 0L, procedure = "rmsecv_chain", variance_factor = 0.3, subset_expansion_factor = 3L, acceptance_factor = 0.1, cv = 3L, preset = "none")`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L2015).

```r
library(n4m)
spec <- n4m_random_frog(top_k = 5)
fit <- n4m_estimator_fit(spec, X_train, y = y_train)
transformed <- n4m_estimator_transform(fit, X_new)
```

Use training and new spectra with the same columns in the same order. Match the response to the sample rows.

**MATLAB / Octave (source-verified):** [`n4m.RolePipeline(steps, featureNames, options)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/RolePipeline.m).

```matlab
addpath('bindings/matlab');
step = struct('method_id', 'selection.random_frog');
step.params = struct('top_k', 5);
model = n4m.RolePipeline({step});
model.fit(X_train, y_train);
transformed = model.transform(X_new);
model.close();
```

Use training and new spectra with the same columns in the same order. Match the response to the sample rows.

**JavaScript / WASM (source-verified):** [`RandomFrog.fit(X_train, y_train)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L9031).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const model = new n4m.RandomFrog({ top_k: 4 });
let selected;
try {
  model.fit(X_train, y_train);
  selected = model.transform(X_new);
} finally {
  model.dispose();
}
```

Use matrices with rows, cols and a row-major Float64Array named data. Use one sample per row. Put the corresponding measured responses in y_train. Keep the same columns for new samples in X_new.

**Rust (source-verified):** [`n4m::roles::Estimator::new`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/rust/n4m/src/roles.rs).

```rust
use n4m::Context;
use n4m::roles::{Estimator, FitInputs, Params};

let ctx = Context::new()?;
let id = "selection.random_frog";
let inputs = FitInputs::new(x).y(y);
let mut params = Params::new(&ctx, id)?;
params.set_int("top_k", 4)?;
let mut model = Estimator::new(&ctx, id, Some(&params))?;
model.fit(&ctx, &inputs)?;
let selected = model.selected_indices()?;
let transformed = model.transform(&ctx, x_new)?;
```

Represent matrices with n4m::MatrixRef. x contains one sample per row. y holds the corresponding measured responses. Keep the same column order for new samples in x_new.

**Registry parity references** 📐

:::{card}
:class-card: external-refs

- 📐 **Primary** — libPLS 1.95 randomfrog_pls (GNU Octave, authors-code): libPLS 1.95 (H. D. Li, co-author of Random Frog) randomfrog_pls with the regression-coefficient criterion, GNU Octave 10.3. Native output compared with the recorded reference draws injected.

- **Secondary** — auswahl 0.9.0 RandomFrog (Python) · `equivalent-on-domain` with `preset=auswahl_0_9`. auswahl 0.9.0 with NumPy 1.26.4 and scikit-learn 1.4.2, fixed PLS parameters and finite single-response designs with numerically resolved comparisons. No visit-count tie crosses the support cutoff. The preset assigns coefficients by position. 3/4 ordered supports exact. Compared numeric fields across all four designs: max abs 0, max rel 0, within atol 1e-12 + rtol 1e-10. The remaining supports differ only at tied visit or mask frequencies. Live comparison in benchmarks/cross_binding/tests/test_selector_package_profiles.py.

- **Parity evidence** — Selected variables equal; every compared trace within absolute tolerance 1e-12 plus relative tolerance 1e-10. `benchmarks/cross_binding/tests/test_qualify_selector_published.py:test_random_frog_libpls`; protocol in [selector published references](../parity/selector_published_references.md). Timings and the per-case comparison are in the anchored campaign.

:::

### Benchmarks

_This source page has no benchmark results. Qualified documentation builds add the recorded scenarios here._

---

_See also_: [benchmark overview](../benchmarks/overview.md) · [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)