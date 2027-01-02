# `spa_select` — SPA — Successive Projections Algorithm

_Group_: **Variable selector** · _Registry tolerance_: `0.0`

## Description

Select wavelengths with low collinearity using successive projections and prediction-error checks.

### Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `validation_fold` | `int` | `-1` | Fold used as the independent validation subset for comparing projection subsets. Minimum `-1`. |
| `m_min` | `int` | `1` | Smallest permitted number of selected wavelengths. Minimum `1`. |
| `m_max` | `int` | `0` | Largest permitted number of selected wavelengths. Minimum `0`. |
| `autoscaling` | `bool` | `false` | Standardize wavelength columns using their calibration variability. |
| `elimination` | `bool` | `true` | Apply the final backward deletion step after the projection search. |
| `procedure` | `enum` | `"qr_prefix_mlr"` | Compare QR prefixes by MLR or fit a fixed-length PLS chain. Values are `qr_prefix_mlr`, `fixed_length_pls`. |
| `top_k` | `int` | `0` | Fixed number of wavelengths in the auswahl preset. Zero takes half. Minimum `0`. |
| `n_components` | `int` | `2` | Maximum components in the auswahl PLS validation fits. Minimum `1`. |
| `cv` | `int` | `5` | Number of contiguous cross-validation folds in the auswahl preset. Minimum `2`. |
| `scale` | `bool` | `true` | Sample-standardize X and y for the auswahl PLS fit. |
| `preset` | `enum` | `"none"` | auswahl_0_9 compares fixed-length projection chains by PLS cross-validation. Values are `none`, `auswahl_0_9`. |

### Presets

`preset="<id>"` applies the values below. Fixed values are the package's conventions; an explicit other value is refused. Defaults are package argument defaults that an explicit value overrides. An explicit value equal to the catalog default counts as unset under a preset; use `preset="none"` to run with explicit options only.

| Preset | Reference | Fixed | Defaults |
|---|---|---|---|
| `auswahl_0_9` | auswahl 0.9.0 SPA | `procedure=fixed_length_pls` | — |

## Explanations

### Bibliographic source

Araújo, M. C. U., Saldanha, T. C. B., Galvão, R. K. H., Yoneyama, T., Chame, H. C. & Visani, V. (2001). *The successive projections algorithm for variable selection in spectroscopic multicomponent analysis*. Chemometrics and Intelligent Laboratory Systems 57(2), 65–73. DOI [10.1016/S0169-7439(01)00119-8](https://doi.org/10.1016/S0169-7439(01)00119-8).

Galvão, R. K. H., Araújo, M. C. U., Fragoso, W. D., Silva, E. C., José, G. E., Soares, S. F. C. & Paiva, H. M. (2008). *A variable elimination method to improve the parsimony of MLR models using the successive projections algorithm*. Chemometrics and Intelligent Laboratory Systems 92(1), 83–91. DOI [10.1016/j.chemolab.2007.12.004](https://doi.org/10.1016/j.chemolab.2007.12.004).

Paiva, H. M., Soares, S. F. C., Galvão, R. K. H. & Araújo, M. C. U. (2012). *A graphical user interface for variable selection employing the Successive Projections Algorithm*. Chemometrics and Intelligent Laboratory Systems 118, 260–266. DOI [10.1016/j.chemolab.2012.05.014](https://doi.org/10.1016/j.chemolab.2012.05.014).

### Mathematical principle

The authors' spa.m (Araújo et al. 2001, with the variable elimination of Galvão et al. 2008). X is mean-centred, and divided by its sample standard deviation with `autoscaling`. From every start column k, which is first rescaled to twice the largest column norm, the projection chain is the column-pivot order of a QR factorisation (LAPACK dgeqp3/dlaqp2 order, first m_max pivots). Each chain prefix of m_min..m_max columns is scored by the PRESS of an MLR with intercept on raw X: on the validation rows, or by leave-one-out cross-validation without them. The first minimum over the prefix length, then over the start, gives the phase-2 subset. The elimination ranks its columns by |b_j·s_j| of the calibration MLR and keeps the smallest number of most relevant columns, at least m_min, whose PRESS falls below PRESS_min·F_0.75(e, e), with e the number of prediction errors. `m_max = 0` selects min(N − 2, K) with leave-one-out and min(N − 1, K) with a validation set. The authors also allow N − 1 under leave-one-out, which gives underdetermined fits; the native method refuses it. The estimator role takes the validation rows from `fold_ids == validation_fold`, or uses leave-one-out when `validation_fold` is −1.

Starting from a selected column, project each remaining candidate onto the complement of the current direction and choose the largest remaining projection norm. Use validation prediction error to select among candidate chains and simplify the retained subset. With auswahl 0.9.0, form raw fixed-length chains by modified Gram–Schmidt. For unit direction $u$, replace each residual $x_j$ by $x_j-u(u^\top x_j)$. Use the chain with lowest mean fold PLS MSE for the requested wavelength budget.

### Appropriate uses

Select wavelengths with low collinearity using successive projections and prediction-error checks.

### Limits and validation

Selecting minimally collinear wavelengths for compact spectrometer or interpretable calibration designs.

SPA's projection criterion is only indirectly response-aware and the starting variable/target subset size can change the result.


The current GUI ships as p-code and is not runnable.

The sources carry no redistribution licence: they are pinned by hash and fetched at run time, never committed.

The comparison checks the wavelengths retained before and after the final elimination step.

### Implementation

The calculation is implemented in `cpp/src/core/spa_selection.cpp`.

The fit requires a varying response. The comparison with the authors’ SPA code covers both the second-stage and final selections. The auswahl 0.9.0 preset uses fixed-length PLS cross-validation.

### Sources and provenance

Current implementation: [cpp/src/core/spa_selection.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/spa_selection.cpp).

## Qualification

Comparison with [octave::spa.m](https://www.ele.ita.br/~kawakami/spa/).

The comparison covers both the second-stage and final selections.

`benchmarks/cross_binding/tests/test_selector_spa_published.py:test_spa_primary`


### API and bindings

**C ABI:** [`n4m_feature_selection_spa_select_v2`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/feature_selection.h#L151) · [`n4m_feature_selection_spa_select`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/feature_selection.h#L737). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`SPA(*, validation_fold=-1, m_min=1, m_max=0, autoscaling=False, elimination=True, procedure='qr_prefix_mlr', top_k=0, n_components=2, cv=5, scale=True, preset='none')`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L9436).

```python
from n4m.roles import SPA

model = SPA()
model.fit(X_train, y_train)
selected = model.transform(X_new)
```

Use one sample per row. Put the corresponding measured responses in y_train. Keep the same columns for new samples in X_new.

**R (source-verified):** [`n4m_spa(validation_fold = -1L, m_min = 1L, m_max = 0L, autoscaling = FALSE, elimination = TRUE, procedure = "qr_prefix_mlr", top_k = 0L, n_components = 2L, cv = 5L, scale = TRUE, preset = "none")`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L2107).

```r
library(n4m)
spec <- n4m_spa()
fit <- n4m_estimator_fit(spec, X_train, y = y_train)
transformed <- n4m_estimator_transform(fit, X_new)
```

Use training and new spectra with the same columns in the same order. Match the response to the sample rows.

**MATLAB / Octave (source-verified):** [`n4m.RolePipeline(steps, featureNames, options)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/RolePipeline.m).

```matlab
addpath('bindings/matlab');
step = struct('method_id', 'selection.spa');
model = n4m.RolePipeline({step});
model.fit(X_train, y_train);
transformed = model.transform(X_new);
model.close();
```

Use training and new spectra with the same columns in the same order. Match the response to the sample rows.

**JavaScript / WASM (source-verified):** [`SPA.fit(X_train, y_train)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L9617).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const model = new n4m.SPA();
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
let id = "selection.spa";
let inputs = FitInputs::new(x).y(y);
let mut model = Estimator::new(&ctx, id, None)?;
model.fit(&ctx, &inputs)?;
let selected = model.selected_indices()?;
let transformed = model.transform(&ctx, x_new)?;
```

Represent matrices with n4m::MatrixRef. x contains one sample per row. y holds the corresponding measured responses. Keep the same column order for new samples in x_new.

### Benchmarks

_This source page has no benchmark results. Qualified documentation builds add the recorded scenarios here._

---

_See also_: [benchmark overview](../benchmarks/overview.md) · [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)