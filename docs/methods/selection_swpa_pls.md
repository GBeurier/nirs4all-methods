# `swpa_pls` — n4m.feature_selection.wrapper.swpa_pls

_Namespace_: **`n4m.feature_selection.wrapper`** · _Fully-qualified_: `n4m.feature_selection.wrapper.swpa_pls` · _Catalog id_: `selection.swpa_pls`

## API surface

**C ABI:** no standalone exported symbol is declared for this method.

**Python (source-verified):** [`SwpaPLS(*, n_components=10, n_runs=1000, window_size=0, ratio=0.75, alpha=0.05, significance_test='rank_sum', permutation_rule='matched_model', seed=0, preset='none')`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L8786).

```python
from n4m.roles import SwpaPLS

model = SwpaPLS()
model.fit(X_train, y_train)
selected = model.transform(X_new)
```

Use one sample per row. Put the corresponding measured responses in y_train. Keep the same columns for new samples in X_new.

**R (source-verified):** [`n4m_swpa_pls(n_components = 10L, n_runs = 1000L, window_size = 0L, ratio = 0.75, alpha = 0.05, significance_test = "rank_sum", permutation_rule = "matched_model", seed = 0L, preset = "none")`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L2085).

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

**JavaScript / WASM (source-verified):** [`SwpaPLS.fit(X_train, y_train)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L9521).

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
| `ratio` | `double` | `0.75` | Fraction of rows sampled for calibration, rounded down. Minimum `0.0`. Maximum `1.0`. |
| `alpha` | `double` | `0.05` | Strict significance cutoff. Minimum `0.0`. Maximum `1.0`. |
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

Sample calibration rows and a feature subwindow independently in each replicate. Tune PLS by calibration LOO PRESS, then predict the complementary rows. For each sampled feature, shuffle its validation values and record the changed error. The Li regression profile uses validation RMSE and a two-sided Mann–Whitney rank-sum test with tie and continuity corrections. A selected feature has a positive mean error increase and a p-value below alpha.

### Appropriate uses

Identify predictors whose perturbation repeatedly worsens predictions across sampled combinations of bands. Run selection inside training folds.

### Limits and validation

One numeric response. The paper demonstrates classification with PLS-LDA. The native regression default applies the same screening idea with PLS1 and RMSE. plsVarSel 0.10.0 spa_pls is the primary regression reference, with known divergences from the Li profile. The authors' libPLS 1.95 spa.m uses PLS-LDA classification and is a known-divergence secondary. Features absent from all draws have no evidence.

### Implementation

Python uses `n4m.roles.method_class('selection.swpa_pls')(...)` and R uses `n4m::n4m_constructor('selection.swpa_pls')(...)`. The generic fit and transform use `cpp/include/n4m/estimator.h`. n_components caps latent variables, n_runs sets the replicate count, ratio sets the calibration share, window_size sets the number of predictors (0 means min(10, p)), alpha sets the strict cutoff and seed controls the native stream. preset='plsvarsel' uses paired signed ranks. permutation_rule=cumulative_prefixes additionally replays the package's tail, loss aggregation, unvisited p-value and fallback decisions. Each draw group contains row and feature permutations followed by one validation-row permutation per sampled column.

### Sources and provenance

https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/swpa_selection.cpp

## Catalog note

Sample rows and feature subwindows repeatedly. Fit a PLS1 calibration on each
subwindow and compare held-out prediction errors before and after independently
permuting each sampled feature. The default uses the two-sample rank-sum
test and requires a positive mean loss increase. This is the regression
adaptation of the paper's PLS-LDA procedure. The plsvarsel preset uses
paired signed ranks and sets permutation_rule=cumulative_prefixes to match
plsVarSel's cumulative permuted loss, reverse one-sided alternative, unvisited
p-values of zero and decreasing-p fallback. Use this preset for stock replay.


_See also_: [methods index](index.md).