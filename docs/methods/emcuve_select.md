# `emcuve_select` — EMCUVE — Ensemble MC-UVE

_Group_: **Variable selector** · _Registry tolerance_: `0.0`
 · [Qualification](#qualification)

## Description

EMCUVE ensemble MC-UVE

### Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `n_components` | `int` | `2` | Number of latent components extracted (k). Minimum `1`. |
| `noise_features` | `int` | `0` | Number of artificial noise variables appended to X for the UVE threshold. Minimum `0`. |
| `noise_scale` | `double` | `1e-10` | Amplitude of the artificial variables used as a noise benchmark. Minimum `0.0`. |
| `noise_seed` | `int` (optional) | `0` | Seed for the appended noise variables. Minimum `0`. |
| `n_ensembles` | `int` | `10` | Number of UVE replicates contributing votes. A feature qualifies at or above the specified vote fraction. Minimum `1`. |
| `vote_threshold` | `double` | `0.5` | Minimum fraction of selecting members, including equality. Minimum `0.0`. Maximum `1.0`. |
| `sample_size` | `int` | `0` | Number of calibration observations used in each resampled fit. Minimum `0`. |
| `n_runs` | `int` | `100` | Number of repeated randomized models or searches used to estimate the final ranking. Minimum `2`. |
| `threshold_mode` | `enum` | `"abs_max"` | Whether to take the absolute value after finding the maximum signed noise stability or before taking the maximum. Values are `abs_max`, `max_abs`. |

A parameter that a call leaves unset (`None` in Python, `NULL` in R) takes the default of this table.

## Explanations

### Bibliographic source

Han, Q.-J., Wu, H.-L., Cai, C.-B., Xu, L. & Yu, R.-Q. (2008). *An ensemble of Monte Carlo uninformative variable elimination for wavelength selection*. Analytica Chimica Acta 612(2), 121–125. Verified primary link: [https://doi.org/10.1016/j.aca.2008.02.032](https://doi.org/10.1016/j.aca.2008.02.032). UVE: Centner, V., Massart, D. L., de Noord, O. E., de Jong, S., Vandeginste, B. M. & Sterna, C. (1996). *Elimination of uninformative variables for multivariate calibration*. Analytical Chemistry 68(21), 3851–3858. Verified primary link: [https://doi.org/10.1021/ac960321m](https://doi.org/10.1021/ac960321m).

### Mathematical principle

Each of K members adds p artificial columns by default, drawing entries uniformly from [0, noise_scale] with noise_scale=1e-10. Fit centred, unscaled PLS with A components on N independent subsets of M distinct calibration rows. For each coefficient, divide the mean across fits by the sample standard deviation (N - 1). A zero coefficient throughout scores zero and a constant nonzero coefficient scores signed infinity. The literal Eq. 4 cutoff is abs(max(signed artificial reliability)). Choose threshold_mode=max_abs to take max(abs(artificial reliability)), the other reading of the cutoff. With multiple targets, each real feature uses the largest absolute reliability across targets and the artificial cutoff pools all targets. A member keeps features meeting its cutoff. Select features with at least rho * K votes, ordered by vote frequency then mean absolute reliability. Set A, M, N, K and rho through n_components, sample_size, n_runs, n_ensembles and vote_threshold. With sample_size=0, M is the larger of A + 1 and three quarters of the calibration rows rounded down. Han et al. used N=100 and K=500 with M from 7 to 20 and rho from 0.2 to 0.8.

### Appropriate uses

Screening wavelengths by aggregating stability votes from independent Monte Carlo calibration runs.

### Limits and validation

A tiny positive vote threshold takes the union of member selections. Features receiving zero votes remain excluded.

### Implementation

The generic draws input takes N records of M distinct zero-based calibration row indices, then one row-major record of rows times noise_features uniforms, for each of the K members. Without records, SplitMix64 starts at noise_seed. The kernel reports vote frequencies, mean absolute real reliability and each member cutoff.

### Sources and provenance

Current implementation: [cpp/src/core/emcuve_selection.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/emcuve_selection.cpp).

## Qualification

No published implementation verified for the Han et al. ensemble procedure.

The aligned stage has equal support and max absolute 1.40e-12, max relative 1.06e-14 (atol 1e-12 + rtol 1e-10). Under the Han defaults the numeric outputs diverge.
`benchmarks/cross_binding/tests/test_emcuve_stage.py:test_emcuve_loo_stage_matches_plsvarsel_on_aligned_policy`


### API and bindings

**C ABI (ABI 2):** [`n4m_feature_selection_emcuve_select_v2`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/feature_selection.h#L408) · [`n4m_feature_selection_emcuve_select`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/feature_selection.h#L722). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`EMCUVE(*, n_components=2, noise_features=0, noise_scale=1e-10, noise_seed=None, n_ensembles=10, vote_threshold=0.5, sample_size=0, n_runs=100, threshold_mode='abs_max')`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L7609).

```python
from n4m.roles import EMCUVE

model = EMCUVE()
model.fit(X_train, y_train)
selected = model.transform(X_new)
```

Use one sample per row. Put the corresponding measured responses in y_train. Keep the same columns for new samples in X_new.

**R (source-verified):** [`n4m_emcuve(n_components = 2L, noise_features = 0L, noise_scale = 1e-10, noise_seed = NULL, n_ensembles = 10L, vote_threshold = 0.5, sample_size = 0L, n_runs = 100L, threshold_mode = "abs_max")`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L1915).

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

**JavaScript / WASM (source-verified):** [`EMCUVE.fit(X_train, y_train)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L8293).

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

**Registry parity references** 📐

:::{card}
:class-card: external-refs

- Qualification is declared in the method's qualification section.

:::

### Benchmarks

_This source page has no benchmark results. Qualified documentation builds add the recorded scenarios here._

---

_See also_: [benchmark overview](../benchmarks/overview.md) · [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)