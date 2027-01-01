# `local_density` — n4m.diagnostics.local_density

_Namespace_: **`n4m.diagnostics`** · _Fully-qualified_: `n4m.diagnostics.local_density` · _Catalog id_: `diagnostics.local_density`

## API surface

**C ABI:** no standalone exported symbol is declared for this method.

**Python (source-verified):** [`LocalDensity(*, valid_mask=(), mode='training', n_neighbors=20, neighbourhood='k_distance', density_offset=0, preset='none')`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L2956).

```python
from n4m.roles import LocalDensity

result = LocalDensity().run(X)
```

Use one sample per row.

**R (source-verified):** [`n4m_local_density(valid_mask = c(), mode = "training", n_neighbors = 20L, neighbourhood = "k_distance", density_offset = 0.0, preset = "none")`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L1029).

```r
library(n4m)
spec <- n4m_local_density()
result <- n4m_run(spec, X)
```

Use one row per sample and one column per feature.

**MATLAB / Octave (source-verified):** [`n4m.procedure(method_id, X, params, reference, Y, aux, outputFormat)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/procedure.m).

```matlab
addpath('bindings/matlab');
result = n4m.procedure('diagnostics.local_density', X);
```

Use one row per sample and one column per feature.

**JavaScript / WASM (source-verified):** [`LocalDensity.run(X)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L3151).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const result = new n4m.LocalDensity().run(X);
```

Use matrices with rows, cols and a row-major Float64Array named data. Use one sample per row.

**Rust (source-verified):** [`n4m::roles::run_procedure`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/rust/n4m/src/roles.rs).

```rust
use n4m::Context;
use n4m::roles::{FitInputs, run_procedure};

let ctx = Context::new()?;
let id = "diagnostics.local_density";
let inputs = FitInputs::new(x);
let result = run_procedure(&ctx, id, None, &inputs)?;
let lof_values = result.double_matrix("lof_values")?;
```

Represent matrices with n4m::MatrixRef. x contains one sample per row.

### Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `valid_mask` | `int_array` | `[]` | Optional completeness mask. Every supplied entry must be one. Minimum `0`. Maximum `1`. |
| `mode` | `enum` | `"training"` | Training scores the calibration population against itself. Novelty scores new spectra against a frozen reference. Values are `training`, `novelty`. |
| `n_neighbors` | `int` | `20` | Neighbour rank for LOF, capped at the reference population size minus one. Minimum `1`. Maximum `2147483647`. |
| `neighbourhood` | `enum` | `"k_distance"` | Include ties at the k-distance or take exactly k neighbours in distance and row order. Values are `k_distance`, `exactly_k`. |
| `density_offset` | `double` | `0.0` | Add this value to the mean reachability distance before inversion, for training and novelty scores. Minimum `0.0`. |
| `preset` | `enum` | `"none"` | sklearn uses exactly k neighbours and adds 1e-10 before taking the reciprocal of the mean reachability distance. Values are `none`, `sklearn`. |

### Presets

`preset="<id>"` applies the values below. Fixed values are the package's conventions; an explicit other value is refused. Defaults are package argument defaults that an explicit value overrides. An explicit value equal to the catalog default counts as unset under a preset; use `preset="none"` to run with explicit options only.

| Preset | Reference | Fixed | Defaults |
|---|---|---|---|
| `sklearn` | scikit-learn 1.9 LocalOutlierFactor | `neighbourhood=exactly_k`, `density_offset=1e-10` | — |

## Explanations

### Bibliographic source

Breunig, Kriegel, Ng and Sander (2000), *LOF: identifying density-based local outliers*, ACM SIGMOD Record 29(2), 93–104, https://doi.org/10.1145/335191.335388.

Reference implementations: R `dbscan::lof` 1.3.0, Hahsler, Piekenbrock and Doran (2019), *dbscan: Fast Density-Based Clustering with R*, Journal of Statistical Software 91(1), 1–30, https://doi.org/10.18637/jss.v091.i01; scikit-learn 1.9.1 `sklearn.neighbors.LocalOutlierFactor`, Pedregosa et al. (2011), *Scikit-learn: Machine Learning in Python*, Journal of Machine Learning Research 12, 2825–2830, https://jmlr.org/papers/v12/pedregosa11a.html.

### Mathematical principle

Let $N_k(p)$ be the reference rows of $p$ at or within its $k$-distance in Euclidean distance (every tie included), $d_k(o)$ the distance of $o$ to its $k$-th nearest reference row, $\mathrm{reach}_k(p,o)=\max(d_k(o),d(p,o))$ and $\mathrm{lrd}_k(p)=1/\mathrm{mean}_{o\in N_k(p)}\mathrm{reach}_k(p,o)$. The score is $\mathrm{LOF}_k(p)=\mathrm{mean}_{o\in N_k(p)}\mathrm{lrd}_k(o)/\mathrm{lrd}_k(p)$, the mean neighbor reachability density divided by the row density. Training mode scores the rows against their own neighborhoods and excludes the row itself; novelty mode fits the reference on `X_target` and scores the query rows against it. The effective $k$ is `n_neighbors` capped by the reference rows minus one, and fewer than two reference rows give no score.

### Appropriate uses

Comparing local density under an explicit representation, population and Euclidean distance protocol; exposing genuine LOF separately from kNN distance-ratio proxies.

### Limits and validation

The default `k_distance` includes all neighbours at or within the k-distance, with no density offset. A ratio of two infinite densities is set to one. The `sklearn` preset takes exactly k neighbours, breaks ties by row index and adds 1e-10 to the mean reachability distance. Use complete data. Without distance ties the preset agreed with scikit-learn 1.9.1 after reversing the sign of its outlier factors. With ties the selected neighbours can differ. Absolute differences reached 0.06 on regular lattices of 25 to 49 points.

### Implementation

The generic procedure `diagnostics.local_density` (since ABI 2.20.0, no dedicated C symbol; Python `n4m.roles.LocalDensity`, R `n4m_local_density`) takes `mode` (`training` default, `novelty`), `neighbourhood` (`k_distance` default, `exactly_k`), `density_offset` (default zero), `n_neighbors` (default 20, at least 1), and an optional `valid_mask` whose entries must all be valid (incomplete data are refused). It reuses cpp/src/core/filters/_vendored/lof.c (`n4m_lof_fit_with_ties`, `n4m_lof_fit`, `n4m_lof_training_scores`, `n4m_lof_score`, brute-force neighbors) on finite Euclidean reference rows. Stock `dbscan::lof` qualifies the default neighbourhood in training mode; scikit-learn qualifies the sklearn preset in both modes.

### Sources and provenance

https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/estimator/intrinsic_diagnostics.cpp; https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/tests/test_intrinsic_diagnostics.py; https://github.com/GBeurier/nirs4all-methods/blob/main/docs/intrinsic_diagnostics_contract.v1.json

## Catalog note

Training excludes the query itself. Novelty uses a fixed reference population. Supply complete spectra. The default includes all ties at the k-distance. The sklearn preset keeps exactly k neighbours in distance and row order.


_See also_: [methods index](index.md).