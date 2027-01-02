# `emcuve_select` — EMCUVE — Ensemble MC-UVE

_Group_: **Variable selector** · _Registry tolerance_: `0.0`

## Description

Identify wavelengths whose PLS coefficients are stable across several calibration resamples.

### Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `n_components` | `int` | `2` | Number of latent components extracted (k). Minimum `1`. |
| `noise_features` | `int` | `0` | Number of artificial predictors per member. Zero adds one per input column. Minimum `0`. |
| `noise_scale` | `double` | `1e-10` | Strictly positive upper bound for uniform artificial noise. |
| `noise_seed` | `int` (optional) | `0` | Seed for the appended noise variables. Minimum `0`. |
| `n_ensembles` | `int` | `10` | Number of UVE replicates contributing votes. A feature qualifies at or above the specified vote fraction. Minimum `1`. |
| `vote_threshold` | `double` | `0.5` | Fraction of votes required, strictly positive and at most one. |
| `sample_size` | `int` | `0` | Rows per fit. The effective size must exceed n_components and cannot exceed the number of rows. Minimum `0`. |
| `n_runs` | `int` | `100` | Number of repeated randomized models or searches used to estimate the final ranking. Minimum `2`. |
| `threshold_mode` | `enum` | `"abs_max"` | Whether to take the absolute value after finding the maximum signed noise stability or before taking the maximum. Values are `abs_max`, `max_abs`. |

A parameter that a call leaves unset (`None` in Python, `NULL` in R) takes the default of this table.

## Explanations

### Bibliographic source

Han, Q.-J., Wu, H.-L., Cai, C.-B., Xu, L. & Yu, R.-Q. (2008). *An ensemble of Monte Carlo uninformative variable elimination for wavelength selection*. Analytica Chimica Acta 612(2), 121–125. DOI [https://doi.org/10.1016/j.aca.2008.02.032](https://doi.org/10.1016/j.aca.2008.02.032). UVE: Centner, V., Massart, D. L., de Noord, O. E., de Jong, S., Vandeginste, B. M. & Sterna, C. (1996). *Elimination of uninformative variables for multivariate calibration*. Analytical Chemistry 68(21), 3851–3858. DOI [https://doi.org/10.1021/ac960321m](https://doi.org/10.1021/ac960321m).

### Mathematical principle

Each of K members adds p artificial columns by default, drawing entries uniformly from [0, noise_scale] with noise_scale=1e-10. Fit centred, unscaled PLS with A components on N independent subsets of M distinct calibration rows. For each coefficient, divide the mean across fits by the sample standard deviation (N - 1). A zero coefficient throughout scores zero and a constant nonzero coefficient scores signed infinity. The default cutoff is abs(max(signed artificial reliability)). Choose threshold_mode=max_abs to take max(abs(artificial reliability)), the other reading of the cutoff. With multiple targets, each real feature uses the largest absolute reliability across targets and the artificial cutoff pools all targets. A member keeps features meeting its cutoff. Select features with at least rho * K votes, ordered by vote frequency then mean absolute reliability. Set A, M, N, K and rho through n_components, sample_size, n_runs, n_ensembles and vote_threshold. With sample_size=0, M is the larger of A + 1 and three quarters of the calibration rows rounded down. A constant response is refused.

With $K$ ensemble members, retain a wavelength with at least $\rho K$ contributing votes, where $\rho$ is the voting fraction. At the defaults, five of ten votes suffice. For signed noise stabilities $s_j$, the cutoff can be $|\max_j s_j|$ or $\max_j|s_j|$.

### Appropriate uses

Identify wavelengths whose PLS coefficients are stable across several calibration resamples.

### Limits and validation

Screening wavelengths by aggregating stability votes from independent Monte Carlo calibration runs.

A tiny positive vote threshold takes the union of member selections. Features receiving zero votes remain excluded.

### Implementation

The calculation is implemented in `cpp/src/core/emcuve_selection.cpp`. No published implementation was verified for this procedure.

### Sources and provenance

Current implementation: [cpp/src/core/emcuve_selection.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/emcuve_selection.cpp).


### API and bindings

**C ABI:** [`n4m_feature_selection_emcuve_select_v2`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/feature_selection.h#L408) · [`n4m_feature_selection_emcuve_select`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/feature_selection.h#L722). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`EMCUVE(*, n_components=2, noise_features=0, noise_scale=1e-10, noise_seed=None, n_ensembles=10, vote_threshold=0.5, sample_size=0, n_runs=100, threshold_mode='abs_max')`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L8699).

```python
from n4m.roles import EMCUVE

model = EMCUVE()
model.fit(X_train, y_train)
selected = model.transform(X_new)
```

Use one sample per row. Put the corresponding measured responses in y_train. Keep the same columns for new samples in X_new.

**R (source-verified):** [`n4m_emcuve(n_components = 2L, noise_features = 0L, noise_scale = 1e-10, noise_seed = NULL, n_ensembles = 10L, vote_threshold = 0.5, sample_size = 0L, n_runs = 100L, threshold_mode = "abs_max")`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L2005).

```r
library(n4m)
spec <- n4m_emcuve()
fit <- n4m_estimator_fit(spec, X_train, y = y_train)
transformed <- n4m_estimator_transform(fit, X_new)
```

Use training and new spectra with the same columns in the same order. Match the response to the sample rows.

**MATLAB / Octave (source-verified):** [`n4m.RolePipeline(steps, featureNames, options)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/RolePipeline.m).

```matlab
addpath('bindings/matlab');
step = struct('method_id', 'selection.emcuve');
model = n4m.RolePipeline({step});
model.fit(X_train, y_train);
transformed = model.transform(X_new);
model.close();
```

Use training and new spectra with the same columns in the same order. Match the response to the sample rows.

**JavaScript / WASM (source-verified):** [`EMCUVE.fit(X_train, y_train)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L8808).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const model = new n4m.EMCUVE();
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
let id = "selection.emcuve";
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