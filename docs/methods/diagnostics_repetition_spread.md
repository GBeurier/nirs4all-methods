# `repetition_spread` — n4m.diagnostics.repetition_spread

_Namespace_: **`n4m.diagnostics`** · _Fully-qualified_: `n4m.diagnostics.repetition_spread` · _Catalog id_: `diagnostics.repetition_spread`

## API surface

**C ABI:** no standalone exported symbol is declared for this method.

**Python (source-verified):** [`RepetitionSpread(*, metric='euclidean', center='mean', covariance='pooled', quantiles=(0.25, 0.5, 0.75))`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L3509).

```python
from n4m.roles import RepetitionSpread

result = RepetitionSpread().run(X, groups=groups)
```

Supply one integer sample ID per row. Repeated scans of the same sample share an ID. Give each row an integer group code.

**R (source-verified):** [`n4m_repetition_spread(metric = "euclidean", center = "mean", covariance = "pooled", quantiles = c(0.25, 0.5, 0.75))`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L1155).

```r
library(n4m)
spec <- n4m_repetition_spread()
result <- n4m_run(spec, X, groups = groups)
```

Supply one integer sample ID per row. Repeated scans of the same sample share an ID. Give a group ID for each row.

**MATLAB / Octave (source-verified):** [`n4m.procedure(method_id, X, params, reference, Y, aux, outputFormat)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/procedure.m).

```matlab
addpath('bindings/matlab');
aux = struct('groups', groups);
result = n4m.procedure('diagnostics.repetition_spread', X, struct(), [], [], aux);
```

Supply one integer sample ID per row. Repeated scans of the same sample share an ID. Give a group ID for each row.

**JavaScript / WASM (source-verified):** [`RepetitionSpread.run(X, undefined, { groups })`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L3705).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const result = new n4m.RepetitionSpread().run(X, undefined, { groups });
```

Use matrices with rows, cols and a row-major Float64Array named data. Supply one integer sample ID per row. Repeated scans of the same sample share an ID. Give each row an integer group code.

**Rust (source-verified):** [`n4m::roles::run_procedure`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/rust/n4m/src/roles.rs).

```rust
use n4m::Context;
use n4m::roles::{FitInputs, run_procedure};

let ctx = Context::new()?;
let id = "diagnostics.repetition_spread";
let inputs = FitInputs::new(x).groups(&groups);
let result = run_procedure(&ctx, id, None, &inputs)?;
let distances = result.double_matrix("distances")?;
```

Represent matrices with n4m::MatrixRef. groups holds a sample identifier for each row. Use one integer group code per row.

### Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `metric` | `enum` | `"euclidean"` | Same choices as paired distances. PCA means Euclidean distance on supplied PCA scores. Values are `euclidean`, `manhattan`, `cosine`, `correlation`, `spectral_angle`, `mahalanobis`, `pca`. |
| `center` | `enum` | `"mean"` | Mean, leave_one_out, first or reference. Reference requires y of the same shape as X, one centre per row. Values are `mean`, `leave_one_out`, `first`, `reference`. |
| `covariance` | `enum` | `"pooled"` | For Mahalanobis use pooled within-sample residuals, first for all raw X rows, or user for independent X_target rows. Values are `pooled`, `first`, `user`. |
| `quantiles` | `double_array` | `[0.25, 0.5, 0.75]` | Probabilities for linearly interpolated quantiles of all defined distances. Minimum `0.0`. Maximum `1.0`. |

## Explanations

### Bibliographic source

Ledoit and Wolf (2004). [A well-conditioned estimator for large-dimensional covariance matrices](https://doi.org/10.1016/S0047-259X(03)00096-4).

### Mathematical principle

Distances share the [paired distance](diagnostics_paired_distances.md) definitions.
The procedure fits no projection. Sample summaries follow ascending group identifiers,
and distances follow the input rows. A singleton has a missing distance even when a
reference was supplied.

For sample $g$ with $n_g$ observations $x_i$, write $c_g=\sum_{i\in g} x_i/n_g$.
The centre $c_i$ is $c_g$, the mean of the other rows
$(n_gc_g-x_i)/(n_g-1)$, the first observed row, or reference row $y_i$.
For metric $D$, the distance is $d_i=D(x_i,c_i)$. With $m_g$ defined distances,
the mean is $\bar d_g=\sum_i d_i/m_g$ and population deviation is
$\sqrt{\sum_i(d_i-\bar d_g)^2/m_g}$, summing over defined distances in the sample.
For pooled Mahalanobis, stack $x_i-c_g$ from nonsingleton samples and apply the
Ledoit–Wolf formula for centred observations with divisor equal to the stacked row count.

### Appropriate uses

Locate atypical replicates by measuring each scan's distance to its sample centre.

Supply one integer group identifier per row of spectra or scores. Use PCA or UMAP
coordinates already computed in a common space. For channel-wise pooled deviations
and intraclass correlations use [preflight repeatability](diagnostics_preflight_repeatability.md).
To apportion variability between factors see [variance components](diagnostics_variance_components.md).

### Limits and validation

In addition to the paired summaries, group_ids indexes sample_count, sample_valid_count,
sample_mean, sample_std and sample_max. singleton_count counts samples with one row.
Samples with no defined distances have missing summaries. The pooled covariance can be
singular for identical repeats. Checks against NumPy, SciPy and scikit-learn cover
unequal sample sizes, nonconsecutive identifiers, singletons and all four centre choices.

### Implementation

The native procedure shares grouped means with statistical diagnostics and the distance kernel with paired distances.

### Sources and provenance

https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/estimator/row_distances.cpp and https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/tests/test_exploration.py

## Qualification

The primary reference uses SciPy cdist on sample means or first rows with NumPy summaries (composed stock primitives).
Balanced groups of four. Euclidean distances, mean or first row centre, sample and global summaries.

## Catalog note

Measure each replicate against its sample centre.


_See also_: [methods index](index.md).