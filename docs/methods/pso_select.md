# `pso_select` — PSO-PLS — Particle Swarm Optimisation

_Group_: **Variable selector** · _Registry tolerance_: `0.0`

## Description

Search wavelength masks collectively to find compact spectral calibrations with low validation error.

### Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `n_components` | `int` | `2` | Number of latent components extracted (k). Minimum `1`. |
| `n_swarm` | `int` | `30` | Number of binary particles. Use at least two. |
| `n_iterations` | `int` | `50` | Number of swarm updates. Including the initial positions gives n_iterations + 1 evaluations of the swarm. Minimum `1`. |
| `w` | `double` | `0.729` | PSO inertia weight on the previous-velocity term. |
| `c1` | `double` | `1.494` | PSO cognitive (personal-best) acceleration coefficient. |
| `c2` | `double` | `1.494` | PSO social (global-best) acceleration coefficient. |
| `v_max` | `double` | `4.0` | Strictly positive bound on the magnitude of each velocity. |
| `cv` | `int` | `3` | Number of cross-validation folds used for comparing candidate calibrations. Minimum `2`. |
| `seed` | `int` (optional) | `0` | Seed that makes random draws reproducible. Minimum `0`. |

A parameter that a call leaves unset (`None` in Python, `NULL` in R) takes the default of this table.

## Explanations

### Bibliographic source

Kennedy, J. & Eberhart, R. C. (1997). *A discrete binary version of the particle swarm algorithm*. IEEE International Conference on Systems, Man, and Cybernetics, vol. 5, 4104–4108. DOI [https://doi.org/10.1109/ICSMC.1997.637339](https://doi.org/10.1109/ICSMC.1997.637339). Particle swarm optimization: Kennedy, J. & Eberhart, R. (1995). IEEE ICNN 1995, vol. 4, 1942–1948. [https://doi.org/10.1109/ICNN.1995.488968](https://doi.org/10.1109/ICNN.1995.488968).

### Mathematical principle

Search binary wavelength subsets by moving a particle swarm according to validation performance.

Each of the `n_swarm` particles is a binary mask over the p variables with a continuous velocity. Positions start uniform on {0, 1} and velocities uniform on [−`v_max`, `v_max`]. Each step evaluates every particle by the CV RMSE of PLS on its variables; a personal best moves only on a strictly smaller RMSE, and the global best is updated once the whole swarm is evaluated (synchronous). The velocity becomes clamp(w v + c1 r1 (pbest − x) + c2 r2 (gbest − x), ±`v_max`) and each bit is set when a uniform draw is below the sigmoid 1 / (1 + e^(−v)). A mask with fewer than `n_components` variables gets random unselected variables turned on until it has `n_components`. The selection is the global-best mask.

### Appropriate uses

Search wavelength masks collectively to find compact spectral calibrations with low validation error.

### Limits and validation

Population-based exploration of binary wavelength masks under a PLS cross-validation RMSE.

The search can overfit the validation folds. Without `fold_ids`, folds are contiguous blocks of rows. Shuffle sorted data first or supply `fold_ids`. A constant response is refused.

A test with two particles forces empty subsets. With inertia and both accelerations set to zero, the search repairs the subsets four times and returns columns 1 and 4.

### Implementation

The calculation is implemented in `cpp/src/core/pso_selection.cpp`.

No published implementation was verified for this combination of binary swarm search and PLS cross-validation.

### Sources and provenance

Current implementation: [cpp/src/core/pso_selection.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/pso_selection.cpp).


### API and bindings

**C ABI:** [`n4m_feature_selection_pso_select`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/feature_selection.h#L283). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`PSO(*, n_components=2, n_swarm=30, n_iterations=50, w=0.729, c1=1.494, c2=1.494, v_max=4, cv=3, seed=None)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L8438).

```python
from n4m.roles import PSO

model = PSO()
model.fit(X_train, y_train)
selected = model.transform(X_new)
```

Use one sample per row. Put the corresponding measured responses in y_train. Keep the same columns for new samples in X_new.

**R (source-verified):** [`n4m_pso(n_components = 2L, n_swarm = 30L, n_iterations = 50L, w = 0.729, c1 = 1.494, c2 = 1.494, v_max = 4.0, cv = 3L, seed = NULL)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L2025).

```r
library(n4m)
spec <- n4m_pso()
fit <- n4m_estimator_fit(spec, X_train, y = y_train)
transformed <- n4m_estimator_transform(fit, X_new)
```

Use training and new spectra with the same columns in the same order. Match the response to the sample rows.

**MATLAB / Octave (source-verified):** [`n4m.RolePipeline(steps, featureNames, options)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/RolePipeline.m).

```matlab
addpath('bindings/matlab');
step = struct('method_id', 'selection.pso');
model = n4m.RolePipeline({step});
model.fit(X_train, y_train);
transformed = model.transform(X_new);
model.close();
```

Use training and new spectra with the same columns in the same order. Match the response to the sample rows.

**JavaScript / WASM (source-verified):** [`PSO.fit(X_train, y_train)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L9076).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const model = new n4m.PSO();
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
let id = "selection.pso";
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