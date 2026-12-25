# `vip_spa_select` — VIP-seeded SPA

_Group_: **Variable selector** · _Registry tolerance_: `0.0`
 · _Parity reference_: **published reference, recorded draws** (auswahl::VIP_SPA)

## Description

VIP_SPA — VIP-mask then SPA greedy

### Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `n_components` | `int` | `2` | Number of latent components extracted (k). Minimum `1`. |
| `vip_threshold` | `double` | `1.0` | Wavelengths must exceed this VIP value to enter the subsequent projections. Minimum `0.0`. |
| `validation_fold` | `int` | `-1` | Fold used as the independent validation subset for comparing projection subsets. Minimum `-1`. |
| `m_min` | `int` | `1` | Smallest permitted number of selected wavelengths. Minimum `1`. |
| `m_max` | `int` | `0` | Largest permitted number of selected wavelengths. Minimum `0`. |
| `autoscaling` | `bool` | `false` | Standardize wavelength columns using their calibration variability. |
| `elimination` | `bool` | `true` | Apply the final backward deletion step after the projection search. |
| `procedure` | `enum` | `"qr_prefix_mlr"` | Run QR prefix MLR or fixed-length PLS on VIP-screened variables. Values are `qr_prefix_mlr`, `fixed_length_pls`. |
| `top_k` | `int` | `0` | Fixed number of screened columns retained by the auswahl preset. Zero takes half. Minimum `0`. |
| `cv` | `int` | `5` | Number of contiguous cross-validation folds in the auswahl preset. Minimum `2`. |
| `scale` | `bool` | `true` | Sample-standardize X and y for the auswahl PLS fit. |
| `preset` | `enum` | `"none"` | auswahl_0_9 uses fixed-length PLS after screening at a VIP threshold of 0.3. Values are `none`, `auswahl_0_9`. |

### Presets

`preset="<id>"` applies the values below. Fixed values are the package's conventions; an explicit other value is refused. Defaults are package argument defaults that an explicit value overrides. An explicit value equal to the catalog default counts as unset under a preset; use `preset="none"` to run with explicit options only.

| Preset | Reference | Fixed | Defaults |
|---|---|---|---|
| `auswahl_0_9` | auswahl 0.9.0 VIP_SPA | `procedure=fixed_length_pls` | `vip_threshold=0.3` |

## Explanations

### Bibliographic source

Wold, S., Sjöström, M. & Eriksson, L. (2001). *PLS-regression: a basic tool of chemometrics*. Chemometrics and Intelligent Laboratory Systems 58(2), 109–130. DOI [10.1016/s0169-7439(01)00155-1](https://doi.org/10.1016/s0169-7439(01)00155-1).

Araújo, M. C. U., Saldanha, T. C. B., Galvão, R. K. H., Yoneyama, T., Chame, H. C. & Visani, V. (2001). *The successive projections algorithm for variable selection in spectroscopic multicomponent analysis*. Chemometrics and Intelligent Laboratory Systems 57(2), 65–73. DOI [10.1016/S0169-7439(01)00119-8](https://doi.org/10.1016/S0169-7439(01)00119-8).

Galvão, R. K. H., Araújo, M. C. U., Fragoso, W. D., Silva, E. C., José, G. E., Soares, S. F. C. & Paiva, H. M. (2008). *A variable elimination method to improve the parsimony of MLR models using the successive projections algorithm*. Chemometrics and Intelligent Laboratory Systems 92(1), 83–91. DOI [10.1016/j.chemolab.2007.12.004](https://doi.org/10.1016/j.chemolab.2007.12.004).

### Mathematical principle

A composition of VIP (Wold et al. 2001) and SPA (Araújo et al. 2001, Galvão et al. 2008). No paper defines a VIP-SPA procedure: auswahl's VIP_SPA carries no reference, and a literature search found none. The VIP scores of the `n_components` centred, unscaled PLS fit of the calibration rows keep the columns with VIP > `vip_threshold`, with a default of 1, the usual VIP cut. If no column passes, the column with the largest VIP is kept alone. The SPA of selection.spa (the authors' spa.m) then runs on those columns with the same calibration/validation rows and options. `m_max` is capped at the SPA limit on the candidates, because the candidate count depends on the data.

### Appropriate uses

Seeding a low-collinearity SPA wavelength sequence from a response-aware VIP ranking.

### Limits and validation

Apply VIP and SPA tuning inside each validation fold. Stock auswahl 0.9.0 VIP_SPA qualifies its own fixed VIP threshold of 0.3 and fixed-length chains scored by PLS cross-validation.

preset=auswahl_0_9 follows auswahl 0.9.0 VIP_SPA. Compute VIP on the full calibration fit, retain only VIP > 0.3, and apply fixed-length auswahl SPA to the surviving raw columns. Re-resolve unspecified cardinality on the screened matrix and require at least one unused screened column. No dedicated paper defines the composition. Set top_k (zero takes half of the survivors), n_components, cv and scale. The VIP threshold and MLR and elimination parameters govern vip_then_authors_spa.

The primary is stock auswahl 0.9.0 VIP_SPA on four single-response designs. The default VIP-then-authors-SPA profile has no verified published implementation.

### Implementation

The native implementation is in `cpp/src/core/vip_spa_selection.cpp`.

### Sources and provenance

Current implementation: [cpp/src/core/vip_spa_selection.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/vip_spa_selection.cpp).


### API and bindings

**C ABI (ABI 2):** [`n4m_feature_selection_vip_spa_select_v2`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/feature_selection.h#L572) · [`n4m_feature_selection_vip_spa_select`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/feature_selection.h#L745). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`VIPSPA(*, n_components=2, vip_threshold=1, validation_fold=-1, m_min=1, m_max=0, autoscaling=False, elimination=True, procedure='qr_prefix_mlr', top_k=0, cv=5, scale=True, preset='none')`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L8621).

```python
from n4m.roles import VIPSPA

model = VIPSPA()
model.fit(X_train, y_train)
selected = model.transform(X_new)
```

Use one sample per row. Put the corresponding measured responses in y_train. Keep the same columns for new samples in X_new.

**R (source-verified):** [`n4m_vip_spa(n_components = 2L, vip_threshold = 1.0, validation_fold = -1L, m_min = 1L, m_max = 0L, autoscaling = FALSE, elimination = TRUE, procedure = "qr_prefix_mlr", top_k = 0L, cv = 5L, scale = TRUE, preset = "none")`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L2055).

```r
library(n4m)
spec <- n4m_vip_spa()
fit <- n4m_estimator_fit(spec, X_train, y = y_train)
transformed <- n4m_estimator_transform(fit, X_new)
```

Use training and new spectra with the same columns in the same order. Match the response to the sample rows.

**MATLAB / Octave (source-verified):** [`n4m.RolePipeline(steps, featureNames, options)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/RolePipeline.m).

```matlab
addpath('bindings/matlab');
step = struct('method_id', 'selection.vip_spa');
model = n4m.RolePipeline({step});
model.fit(X_train, y_train);
transformed = model.transform(X_new);
model.close();
```

Use training and new spectra with the same columns in the same order. Match the response to the sample rows.

**JavaScript / WASM (source-verified):** [`VIPSPA.fit(X_train, y_train)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L9407).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const model = new n4m.VIPSPA();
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
let id = "selection.vip_spa";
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

- 📐 **Primary** — auswahl::VIP_SPA (Python, established-package): Use preset=auswahl_0_9. Stock auswahl 0.9.0 VIP_SPA owns screening and selection. Exact support on four single-response designs. The reported diagnostic mask is derived from the observed VIP scores. The native and published calls use the same calibration matrix.

:::

### Benchmarks

_This source page has no benchmark results. Qualified documentation builds add the recorded scenarios here._

---

_See also_: [benchmark overview](../benchmarks/overview.md) · [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)