# `swpa_pls` — Subwindow permutation analysis with PLS

_Python_ `n4m.roles.SwpaPLS` · _Catalogue ID_ `selection.swpa_pls`

## API surface

**C ABI:** no standalone exported symbol is declared for this method.

**Python (source-verified):** [`SwpaPLS(*, n_components=10, n_runs=1000, window_size=0, ratio=0.75, alpha=0.05, significance_test='rank_sum', permutation_rule='matched_model', seed=0, preset='none')`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L9554).

```python
from n4m.roles import SwpaPLS

model = SwpaPLS()
model.fit(X_train, y_train)
selected = model.transform(X_new)
```

Use one sample per row. Put the corresponding measured responses in y_train. Keep the same columns for new samples in X_new.

**R (source-verified):** [`n4m_swpa_pls(n_components = 10L, n_runs = 1000L, window_size = 0L, ratio = 0.75, alpha = 0.05, significance_test = "rank_sum", permutation_rule = "matched_model", seed = 0L, preset = "none")`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L2125).

```r
library(n4m)
spec <- n4m_swpa_pls()
fit <- n4m_estimator_fit(spec, X_train, y = y_train)
transformed <- n4m_estimator_transform(fit, X_new)
```

Use training and new spectra with the same columns in the same order. Match the response to the sample rows.

**MATLAB / Octave (source-verified):** [`n4m.RolePipeline(steps, featureNames, options)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/RolePipeline.m).

```matlab
addpath('bindings/matlab');
step = struct('method_id', 'selection.swpa_pls');
model = n4m.RolePipeline({step});
model.fit(X_train, y_train);
transformed = model.transform(X_new);
model.close();
```

Use training and new spectra with the same columns in the same order. Match the response to the sample rows.

**JavaScript / WASM (source-verified):** [`SwpaPLS.fit(X_train, y_train)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L9751).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const model = new n4m.SwpaPLS();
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
use n4m::roles::{Estimator, FitInputs};

let ctx = Context::new()?;
let id = "selection.swpa_pls";
let inputs = FitInputs::new(x).y(y);
let mut model = Estimator::new(&ctx, id, None)?;
model.fit(&ctx, &inputs)?;
let selected = model.selected_indices()?;
let transformed = model.transform(&ctx, x_new)?;
```

Represent matrices with n4m::MatrixRef. x contains one sample per row. y holds the corresponding measured responses. Keep the same column order for new samples in x_new.

### Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `n_components` | `int` | `10` | Maximum number of latent components tried per subwindow, 10 by default as in plsVarSel. Each fit lowers it to the window size minus one and to the calibration rows. Minimum `1`. |
| `n_runs` | `int` | `1000` | Number of independently sampled submodels. Minimum `1`. |
| `window_size` | `int` | `0` | Number of sampled features per fit. Zero uses the smaller of ten and the input width. Minimum `0`. |
| `ratio` | `double` | `0.75` | Calibration fraction strictly between zero and one. Allow at least three calibration rows and two validation rows. |
| `alpha` | `double` | `0.05` | Strict significance cutoff. The default procedure can return an empty selection, for example when alpha is zero. Minimum `0.0`. Maximum `1.0`. |
| `significance_test` | `enum` | `"rank_sum"` | Compare prediction losses by rank sum or paired signed ranks. Values are `rank_sum`, `signed_rank`. |
| `permutation_rule` | `enum` | `"matched_model"` | Compare matched models by default. The plsvarsel preset accumulates permuted losses over prefixes, reverses the signed-rank tail, gives unvisited features zero p-values and falls back to the largest p-values. Values are `matched_model`, `cumulative_prefixes`. |
| `seed` | `int` | `0` | Seed for native row, feature and validation permutations. Minimum `0`. |
| `preset` | `enum` | `"none"` | plsvarsel pairs each submodel with its permutation for signed ranks and uses permutation_rule=cumulative_prefixes. Values are `none`, `plsvarsel`. |

### Presets

`preset="<id>"` applies the values below. Fixed values are the package's conventions; an explicit other value is refused. Defaults are package argument defaults that an explicit value overrides. An explicit value equal to the catalog default counts as unset under a preset; use `preset="none"` to run with explicit options only.

| Preset | Reference | Fixed | Defaults |
|---|---|---|---|
| `plsvarsel` | plsVarSel 0.10.0 spa_pls | `significance_test=signed_rank`, `permutation_rule=cumulative_prefixes` | — |

## Explanations

### Bibliographic source

Li, H.-D., Zeng, M.-M., Tan, B.-B., Liang, Y.-Z., Xu, Q.-S. & Cao, D.-S. (2010). *Recipe for revealing informative metabolites based on model population analysis*. Metabolomics 6(3), 353–361. [DOI](https://doi.org/10.1007/s11306-010-0213-z).

### Mathematical principle

Independently sample a calibration subset and a feature subwindow in each replicate. Use leave-one-out PRESS to tune PLS1 and predict the complementary rows. Permute one included feature at a time in the validation set and predict again. The Li regression adaptation uses a two-sided rank-sum test and requires an increase in mean error. The plsVarSel preset can use paired ranks or replay the package's specific one-sided tail, cumulative permuted loss and selection fallback.

For a validation set $V_r$ in replicate $r$, record

$$
e_r = \sqrt{\frac{1}{|V_r|}\sum_{i\in V_r}(y_i-\widehat y_i)^2}.
$$

Compare $e_r$ with the permuted error $e_{rj}$ across replicates that contain
feature $j$. The default uses the continuity-corrected rank sum with ties averaged.
Retain $j$ when the rank-sum p-value is below $\alpha$ and $\overline{e_{rj}-e_r}>0$.

### Appropriate uses

Find predictors whose permutation consistently worsens held-out calibration predictions.

### Limits and validation

Use for spectra with multiple predictive or interfering bands. Sampling feature subwindows repeatedly lets the same feature compete in different contexts.

Using the same permutations as plsVarSel 0.10.0, the comparison checks the selection order, component counts, p-values and prediction errors for the `plsvarsel` preset.

### Implementation

The calculation is implemented in `cpp/src/core/swpa_selection.cpp`.

The regression comparison uses plsVarSel 0.10.0 spa_pls with `preset="plsvarsel"`. The classification procedure in libPLS 1.95 addresses a different response type.

### Sources and provenance

https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/swpa_selection.cpp

## Qualification

Comparison with [plsVarSel::spa_pls 0.10.0](https://cran.r-project.org/package=plsVarSel) using `preset="plsvarsel"`.

**Compared outputs**  
Ordered support, p-values, component choices, baseline and perturbed errors.

`benchmarks/cross_binding/tests/test_swpa_pls_reference.py:test_swpa_pls_live_reference`

## Catalog note

Sample rows and feature subwindows repeatedly. Fit a PLS1 calibration on each
subwindow and compare held-out prediction errors before and after independently
permuting each sampled feature. The default uses the two-sample rank-sum
test and requires a positive mean loss increase. This is the regression
adaptation of the paper's PLS-LDA procedure. The plsvarsel preset uses
paired signed ranks and sets permutation_rule=cumulative_prefixes to match
plsVarSel's cumulative permuted loss, reverse one-sided alternative, unvisited
p-values of zero and decreasing-p fallback. Use this preset to reproduce plsVarSel 0.10.0.


_See also_: [methods index](index.md).