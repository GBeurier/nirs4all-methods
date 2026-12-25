# `st_select` — ST-PLS — Soft-threshold PLS

_Group_: **Variable selector** · _Registry tolerance_: `0.0`
 · _Parity reference_: **published reference, recorded draws** (plsVarSel::stpls (validation='CV') PRESS and coefficients)

## Description

ST-PLS soft-thresholded sparse PLS

### Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `n_components` | `int` | `5` | Number of latent components extracted (k). Minimum `1`. |
| `shrink` | `double_array` | `[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]` | Candidate thresholds applied to the maximum-normalized component weights. |
| `n_segments` | `int` | `10` | Number of cross-validation segments used to compare PLS calibrations. Minimum `2`. |
| `seed` | `int` | `0` | Seed that makes random draws reproducible. Minimum `0`. |

## Explanations

### Bibliographic source

Sæbø, S., Almøy, T., Aarøe, J. & Aastveit, A. H. (2008). *ST-PLS: a multi-directional nearest shrunken centroid type classifier via PLS*. Journal of Chemometrics 22(1), 54–62. Verified primary link: [https://doi.org/10.1002/cem.1101](https://doi.org/10.1002/cem.1101).

### Mathematical principle

For each shrinkage s of the `shrink` grid and each component, the loading weight w = X'u / max |X'u| of the centred, deflated X is soft-thresholded (|w_j| < s gives 0, otherwise sign(w_j)(|w_j| − s)) and normalised; t = X w and the deflation follow PLS. Several responses iterate u from the response of largest sum of squares until the scores converge. `n_segments` random CV segments give the PRESS of every (components, shrinkage) pair; the pair of least PRESS summed over responses is refitted on all rows, and the variables with a nonzero coefficient for some response are selected.

### Appropriate uses

Sparse PLS by soft-thresholding the loading weights, with the (components, shrinkage) pair chosen by cross-validated PRESS.

### Limits and validation

The variables kept depend on the shrinkage grid and the random CV segments; the CV minimum over the grid is optimistic.

### Implementation

The direct function takes n_components, a shrink grid, n_segments and the seed used to generate CV segments.

### Sources and provenance

Current implementation: [cpp/src/core/st_selection.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/st_selection.cpp).

## Qualification

Primary reference: plsVarSel::stpls (validation='CV') PRESS and coefficients 0.10.0.
Partial output, single response. stpls(y ~ X, ncomp=n_components, shrink, validation='CV', segments=n_segments) with the recorded pls::cvsegments permutation injected through draws: cv_press over the whole (shrink, component) grid, and coefficients and selected_indices (nonzero coefficients) of the stpls fit at the first minimum of that PRESS (component varying fastest). The minimum search is the ST-PLS selection rule applied to the package PRESS.

Orthogonal predictors, one component and shrink=0.
Exact support [0] and coefficients [3, 0].

The native witness checks the stated analytic or limiting prediction through the public binding.
`bindings/python/tests/test_reference_selection_witnesses.py:test_st_select_unshrunk_orthogonal_single_component`


### API and bindings

**C ABI (ABI 2):** [`n4m_feature_selection_st_select_v2`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/feature_selection.h#L500) · [`n4m_feature_selection_st_select`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/feature_selection.h#L637). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`ST(*, n_components=5, shrink=(0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9), n_segments=10, seed=0)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L8389).

```python
from n4m.roles import ST

model = ST()
model.fit(X_train, y_train)
selected = model.transform(X_new)
```

Use one sample per row. Put the corresponding measured responses in y_train. Keep the same columns for new samples in X_new.

**R (source-verified):** [`n4m_st(n_components = 5L, shrink = c(0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9), n_segments = 10L, seed = 0L)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L2019).

```r
library(n4m)
spec <- n4m_st()
fit <- n4m_estimator_fit(spec, X_train, y = y_train)
transformed <- n4m_estimator_transform(fit, X_new)
```

Use training and new spectra with the same columns in the same order. Match the response to the sample rows.

**MATLAB / Octave (source-verified):** [`n4m.RolePipeline(steps, featureNames, options)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/RolePipeline.m).

```matlab
addpath('bindings/matlab');
step = struct('method_id', 'selection.st');
model = n4m.RolePipeline({step});
model.fit(X_train, y_train);
transformed = model.transform(X_new);
model.close();
```

Use training and new spectra with the same columns in the same order. Match the response to the sample rows.

**JavaScript / WASM (source-verified):** [`ST.fit(X_train, y_train)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L9124).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const model = new n4m.ST();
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
let id = "selection.st";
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

- 📐 **Primary** — plsVarSel::stpls (validation='CV') PRESS and coefficients (R, established-package): 4 cells on the band 40 x 30 and latent-reflectance 40 x 120 designs, two grids each: maximum absolute 6.22e-15, maximum budget ratio 0.00121. CRAN plsVarSel 0.10.0 on pls 2.8-5, R 4.3.3. benchmarks/cross_binding/tests/test_partial_output_references.py::test_partial_output_reference. Native output compared with the recorded reference draws injected.

- **Parity evidence** — Every element within atol 1e-12 + rtol 1e-10 (maximum 6.2e-15); exact support. `benchmarks/cross_binding/tests/test_partial_output_references.py:test_partial_output_reference`; protocol in [selector published references](../parity/selector_published_references.md). Timings and the per-case comparison are in the anchored campaign.

:::

### Benchmarks

_This source page has no benchmark results. Qualified documentation builds add the recorded scenarios here._

---

_See also_: [benchmark overview](../benchmarks/overview.md) · [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)