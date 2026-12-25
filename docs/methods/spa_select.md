# `spa_select` — SPA — Successive Projections Algorithm

_Group_: **Variable selector** · _Registry tolerance_: `0.0`
 · _Parity reference_: **published reference, recorded draws** (octave::spa.m (stock))

## Description

SPA Successive Projections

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
| `auswahl_0_9` | auswahl 0.9.0 SPA | `procedure=fixed_length_pls`, `null_projection=first_remaining` | — |

## Explanations

### Bibliographic source

Araújo, M. C. U., Saldanha, T. C. B., Galvão, R. K. H., Yoneyama, T., Chame, H. C. & Visani, V. (2001). *The successive projections algorithm for variable selection in spectroscopic multicomponent analysis*. Chemometrics and Intelligent Laboratory Systems 57(2), 65–73. DOI [10.1016/S0169-7439(01)00119-8](https://doi.org/10.1016/S0169-7439(01)00119-8).

Galvão, R. K. H., Araújo, M. C. U., Fragoso, W. D., Silva, E. C., José, G. E., Soares, S. F. C. & Paiva, H. M. (2008). *A variable elimination method to improve the parsimony of MLR models using the successive projections algorithm*. Chemometrics and Intelligent Laboratory Systems 92(1), 83–91. DOI [10.1016/j.chemolab.2007.12.004](https://doi.org/10.1016/j.chemolab.2007.12.004).

Paiva, H. M., Soares, S. F. C., Galvão, R. K. H. & Araújo, M. C. U. (2012). *A graphical user interface for variable selection employing the Successive Projections Algorithm*. Chemometrics and Intelligent Laboratory Systems 118, 260–266. DOI [10.1016/j.chemolab.2012.05.014](https://doi.org/10.1016/j.chemolab.2012.05.014).

### Mathematical principle

The authors' spa.m (Araújo et al. 2001, with the variable elimination of Galvão et al. 2008). X is mean-centred, and divided by its sample standard deviation with `autoscaling`. From every start column k, which is first rescaled to twice the largest column norm, the projection chain is the column-pivot order of a QR factorisation (LAPACK dgeqp3/dlaqp2 order, first m_max pivots). Each chain prefix of m_min..m_max columns is scored by the PRESS of an MLR with intercept on raw X: on the validation rows, or by leave-one-out cross-validation without them. The first minimum over the prefix length, then over the start, gives the phase-2 subset. The elimination ranks its columns by |b_j·s_j| of the calibration MLR and keeps the smallest number of most relevant columns, at least m_min, whose PRESS falls below PRESS_min·F_0.75(e, e), with e the number of prediction errors. `m_max = 0` selects min(N − 2, K) with leave-one-out and min(N − 1, K) with a validation set. The authors also allow N − 1 under leave-one-out, which gives underdetermined fits; the native method refuses it. The estimator role takes the validation rows from `fold_ids == validation_fold`, or uses leave-one-out when `validation_fold` is −1.

### Appropriate uses

Selecting minimally collinear wavelengths for compact spectrometer or interpretable calibration designs.

### Limits and validation

SPA's projection criterion is only indirectly response-aware and the starting variable/target subset size can change the result.

preset=auswahl_0_9 follows auswahl 0.9.0 SPA. Start a fixed-length chain at each raw column. For a normalized residual direction u, subtract u times its dot product with each remaining column; the first largest residual norm determines the next wavelength. Rank complete chains by mean fold MSE from contiguous K-fold PLS. Keep the first minimum-scoring chain and return the support in input order. Choose top_k (zero takes half), n_components, cv and scale. Scaling acts on PLS calibration only; m_min, m_max, autoscaling and elimination govern the authors’ profile.

Primary reference is the authors’ SPA GUI in GNU Octave. R plsVarSel 0.10.0 spa_pls is sub-window permutation analysis, a different method.

### Implementation

The native implementation is in `cpp/src/core/spa_selection.cpp`.

### Sources and provenance

Current implementation: [cpp/src/core/spa_selection.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/spa_selection.cpp).


### API and bindings

**C ABI (ABI 2):** [`n4m_feature_selection_spa_select_v2`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/feature_selection.h#L151) · [`n4m_feature_selection_spa_select`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/feature_selection.h#L737). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`SPA(*, validation_fold=-1, m_min=1, m_max=0, autoscaling=False, elimination=True, procedure='qr_prefix_mlr', top_k=0, n_components=2, cv=5, scale=True, preset='none')`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L8286).

```python
from n4m.roles import SPA

model = SPA()
model.fit(X_train, y_train)
selected = model.transform(X_new)
```

Use one sample per row. Put the corresponding measured responses in y_train. Keep the same columns for new samples in X_new.

**R (source-verified):** [`n4m_spa(validation_fold = -1L, m_min = 1L, m_max = 0L, autoscaling = FALSE, elimination = TRUE, procedure = "qr_prefix_mlr", top_k = 0L, n_components = 2L, cv = 5L, scale = TRUE, preset = "none")`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L2005).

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

**JavaScript / WASM (source-verified):** [`SPA.fit(X_train, y_train)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L9028).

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

**Registry parity references** 📐

:::{card}
:class-card: external-refs

- 📐 **Primary** — octave::spa.m (stock) (GNU Octave, authors-code): Original gui_spa.zip SHA-256-pinned spa.m, projections_qr.m and validation.m in GNU Octave 10.3.0 with statistics 1.7.7. Plotting and progress shims only. Both returned support sets are measured. The 56 archived holdout and leave-one-out cases compare both supports exactly. The native and published calls use the same calibration matrix.

- **Secondary** — auswahl 0.9.0 SPA (Python) · `equivalent-on-domain` with `preset=auswahl_0_9`. auswahl 0.9.0 with NumPy 1.26.4 and scikit-learn 1.4.2, fixed PLS parameters and finite single-response designs with numerically resolved comparisons. 4/4 ordered supports exact. Compared numeric fields across all four designs: max abs 7.11e-15, max rel 3.51e-16, within atol 1e-12 + rtol 1e-10. Live comparison in benchmarks/cross_binding/tests/test_selector_package_profiles.py.

- **Parity evidence** — Both support sets match exactly in all 56 cells. Projection and PRESS traces remain native diagnostics. `benchmarks/cross_binding/tests/test_selector_spa_published.py:test_spa_primary`; protocol in [selector published references](../parity/selector_published_references.md). Timings and the per-case comparison are in the anchored campaign.

- 📐 **`ref.matlab_gui_spa`** (matlab · gui_spa) — `gui_spa` sha256:fd33d143035dad5f0a93334b79ea18501321617ee5600fa230f1d0b7e1bdb173 · exact selected-variable set (Jaccard = 1) — Stock spa.m with leave-one-out validation and final elimination.

- 📐 **`ref.r_plsvarsel`** (R · plsvarsel) — `plsVarSel` 0.10.0 · diagnostic comparison — R `plsVarSel::spa_pls` — sub-window permutation analysis, a different method under the SPA acronym (known divergence).

:::

### Benchmarks

_This source page has no benchmark results. Qualified documentation builds add the recorded scenarios here._

---

_See also_: [benchmark overview](../benchmarks/overview.md) · [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)