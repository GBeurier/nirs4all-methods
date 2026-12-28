# `bve_select` — BVE — Backward Variable Elimination

_Group_: **Variable selector** · _Registry tolerance_: `0.0`
 · _Parity reference_: **published reference, recorded draws** (plsVarSel::bve_pls)

## Description

Backward Variable Elimination

### Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `n_components` | `int` | `10` | Number of latent components extracted (k). Minimum `1`. |
| `ratio` | `double` | `0.75` | Calibration fraction used for each candidate split or resampling run. Minimum `0.0`. Maximum `1.0`. |
| `vip_threshold` | `double` | `1.0` | BVE cutoff used to decide whether low-VIP wavelengths are eligible for elimination. |
| `seed` | `int` | `0` | Seed that makes random draws reproducible. Minimum `0`. |

## Explanations

### Bibliographic source

Mehmood, T., Martens, H., Sæbø, S., Warringer, J. & Snipen, L. (2011). *A partial least squares based algorithm for parsimonious variable selection*. Algorithms for Molecular Biology 6, 27. Verified primary link: [https://doi.org/10.1186/1748-7188-6-27](https://doi.org/10.1186/1748-7188-6-27). The VIP backward elimination of this algorithm is R plsVarSel `bve_pls`. Backward variable selection for PLS: Fernández Pierna, J. A., Abbas, O., Baeten, V. & Dardenne, P. (2009). *A Backward Variable Selection method for PLS regression (BVSPLS)*. Analytica Chimica Acta 642(1–2), 89–93. [https://doi.org/10.1016/j.aca.2008.12.002](https://doi.org/10.1016/j.aca.2008.12.002).

### Mathematical principle

One permutation of the rows splits them: the first floor(n · `ratio`) calibrate, the others test. Each iteration fits kernel PLS on the calibration rows with up to min(`n_components`, variables − 1) components, takes the number of components at the first minimum of the leave-one-out PRESS, refits, and records the test error sqrt(Σ (y_test − ŷ)²) of the current set. It then removes the variables whose VIP is below `vip_threshold` (the `n_components` smallest VIPs when no more than `n_components` + 1 fall under it) and the calibration columns of zero variance. The loop stops when no more than `n_components` + 1 variables remain. The selection is the set recorded at the first minimum of the test error; as in plsVarSel, the error of an iteration is measured before its removal and the set returned is the one after it.

### Appropriate uses

Backward elimination of low-VIP variables on one calibration/test split.

### Limits and validation

One random split decides the stopping point, so the selection varies with the split; correlated variables share VIP and need validation outside the split.

### Implementation

`cpp/src/core/bve_selection.cpp` with the elimination path shared with REP-PLS (`cpp/src/core/rep_selection.cpp`). Primary reference: R plsVarSel 0.10 `bve_pls` (pls 2.8-5), written by the method's authors; no secondary reference. The direct C function takes `n_components`, `ratio`, `vip_threshold` and the `seed` of the split permutation. The native result is proven against the primary reference with its recorded random draws injected through the `draws` fit input: the selected variables and the exposed criteria agree within atol 1e-12 + rtol 1e-10 ([selector published references](../parity/selector_published_references.md)).

### Sources and provenance

Current implementation: [cpp/src/core/bve_selection.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/bve_selection.cpp).


### API and bindings

**C ABI (ABI 2):** [`n4m_feature_selection_bve_select_v2`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/feature_selection.h#L339) · [`n4m_feature_selection_bve_select`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/feature_selection.h#L592). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`BVE(*, n_components=10, ratio=0.75, vip_threshold=1, seed=0)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L7876).

```python
from n4m.roles import BVE

model = BVE()
model.fit(X_train, y_train)
selected = model.transform(X_new)
```

Use one sample per row. Put the corresponding measured responses in y_train. Keep the same columns for new samples in X_new.

**R (source-verified):** [`n4m_bve(n_components = 10L, ratio = 0.75, vip_threshold = 1.0, seed = 0L)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L1965).

```r
library(n4m)
spec <- n4m_bve()
fit <- n4m_estimator_fit(spec, X_train, y = y_train)
transformed <- n4m_estimator_transform(fit, X_new)
```

Use training and new spectra with the same columns in the same order. Match the response to the sample rows.

**MATLAB / Octave (source-verified):** [`n4m.RolePipeline(steps, featureNames, options)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/RolePipeline.m).

```matlab
addpath('bindings/matlab');
step = struct('method_id', 'selection.bve');
model = n4m.RolePipeline({step});
model.fit(X_train, y_train);
transformed = model.transform(X_new);
model.close();
```

Use training and new spectra with the same columns in the same order. Match the response to the sample rows.

**JavaScript / WASM (source-verified):** [`BVE.fit(X_train, y_train)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L8529).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const model = new n4m.BVE();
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
let id = "selection.bve";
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

- 📐 **Primary** — plsVarSel::bve_pls (R, established-package): R plsVarSel 0.10.0 (Liland, Mehmood, Saebo) on pls 2.8-5: bve_pls with its calibration/test split recorded (base::sample). Native output compared with the recorded reference draws injected.

- **Parity evidence** — Selected variables equal; every compared trace within absolute tolerance 1e-12 plus relative tolerance 1e-10. `benchmarks/cross_binding/tests/test_qualify_selector_published.py:test_bve_plsvarsel`; protocol in [selector published references](../parity/selector_published_references.md). Timings and the per-case comparison are in the anchored campaign.

:::

### Benchmarks

_This source page has no benchmark results. Qualified documentation builds add the recorded scenarios here._

---

_See also_: [benchmark overview](../benchmarks/overview.md) · [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)