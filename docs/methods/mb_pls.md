# `mb_pls` — Multi-block PLS (Westerhuis 1998)

_Group_: **Multi-block / cross-modal** · _Registry tolerance_: `1e-10`
 · _Parity reference_: **published reference, recorded draws** (MBAnalysis::MBPLS)

## Description

MB-PLS (Westerhuis 1998, multiblock::mbpls defaults)

> **Registry note** — Stock MBAnalysis::MBPLS fit and predict on the matched block-scaling profile.

### Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `n_components` | `int` | `2` | Number of latent components extracted (k). Minimum `1`. |
| `block_weighting` | `enum` | `"sqrt_width"` | Choose how width or calibration inertia determines the magnitude of each centred feature block. Values are `sqrt_width`, `none`, `sum_squares`, `uniform_inertia`. |
| `solver` | `enum` | `"nipals"` | Select the inner PLS algorithm, using NIPALS or SIMPLS on the concatenated calibrated blocks. Values are `nipals`, `simpls`. |
| `max_iter` | `int` | `500` | Maximum NIPALS iterations per latent component. Minimum `1`. |
| `tol` | `double` | `1e-06` | Positive threshold on the squared distance between successive normalized weights. Minimum `0`. |
| `standardize` | `bool` | `false` | Apply calibration sample standard deviations to X columns and responses before block weighting, restoring prediction units. |
| `scale_y` | `bool` | `false` | Divide each centred response by its calibration sample standard deviation (denominator n-1, one for a constant response) before the fit, and give coefficients and predictions in the original units. It changes only fits with several responses. |
| `preset` | `enum` | `"none"` | mbanalysis_2_1_1 disables block weighting. multiblock_0_8_10 centers each query batch independently. Values are `none`, `multiblock_0_8_10`, `mbanalysis_2_1_1`. |

### Presets

`preset="<id>"` applies the values below. Fixed values are the package's conventions; an explicit other value is refused. Defaults are package argument defaults that an explicit value overrides. An explicit value equal to the catalog default counts as unset under a preset; use `preset="none"` to run with explicit options only.

| Preset | Reference | Fixed | Defaults |
|---|---|---|---|
| `multiblock_0_8_10` | multiblock 0.8.10 predict.mbpls with independent query centering and square root block widths | `query_scope=query` | — |
| `mbanalysis_2_1_1` | MBAnalysis 2.1.1 MBPLS with centered predictors without block weighting | `block_weighting=none` | — |

## Explanations

### Bibliographic source

Westerhuis, J. A., Kourti, T. and MacGregor, J. F. (1998). Analysis of multiblock and
hierarchical PCA and PLS models. Journal of Chemometrics 12(5), 301-321.
[DOI](https://doi.org/10.1002/(SICI)1099-128X(199809/10)12:5%3C301::AID-CEM515%3E3.0.CO;2-S).

Liland, K. H. (2025). multiblock: Multiblock Data Fusion in Statistics and Machine Learning.
R package version 0.8.10. [Publication](https://CRAN.R-project.org/package=multiblock).

Baum, A. and Vermue, L. (2019). Multiblock PLS: Block dependent prediction modeling for
Python. Journal of Open Source Software 4(34), 1190.
[DOI](https://doi.org/10.21105/joss.01190).

Bougeard, S. and Dray, S. (2018). Supervised Multiblock Analysis in R with the ade4 Package.
Journal of Statistical Software 86(1), 1–17. [DOI](https://doi.org/10.18637/jss.v086.i01).

### Mathematical principle

Centre each predictor block and the responses on calibration rows. Scale the blocks according to the chosen weighting and fit PLS to their concatenation. Apply the same calibration transformation to queries. With scaling disabled, MBAnalysis 2.1.1 gives each block a divisor of one. This reference variant changes predictions when widths differ. The `mbanalysis_2_1_1` preset fixes `block_weighting=none`. The held-out check measures both fits.

For centred block $X_b$ with width $p_b$, let $S_b=\|X_b\|_F^2$. Divide it by $d_b$, with $d_b=\sqrt{p_b}$ by default, $1$ for no block weighting, $S_b$ for sum-of-squares weighting or $\sqrt{S_b B/n}$ for uniform inertia with $B$ blocks and $n$ calibration rows. Fit the selected PLS solver to $[X_1/d_1,\ldots,X_B/d_B]$ and use the fitted centring and divisors when predicting.

### Appropriate uses

Fit a joint latent calibration while limiting the contribution of blocks with many wavelengths.

Use for aligned spectral ranges or measurements from several instruments. Choose weights that make sense for the blocks' units and variability. Validate the combined predictor on held-out specimens.

### Limits and validation

Eight stock cells pass (1–2 responses and 2–3 components), maximum absolute 3.55e-15 and relative 4.56e-14. The four unequal-width default-weighting probes exceed budget.
With `scale_y=True`, four cells with two responses in different units pass, maximum absolute 3.42e-13 and relative 4.07e-14, directly and through the pipeline of the R SDK.

### Implementation

The MBPLS role accepts a block-width vector with the calibration matrix and exports an affine
predictor in the original feature coordinates. [Native
implementation](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/mb_pls.cpp).

MBAnalysis::MBPLS 2.1.1. Three blocks with scale=FALSE, scale.block=FALSE and scale.Y=FALSE, or scale.Y=TRUE with `scale_y=True`. Use block_weighting=none for unequal widths.

### Sources and provenance

Current implementation: [cpp/src/core/mb_pls.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/mb_pls.cpp).

## Qualification

Primary reference: MBAnalysis::MBPLS 2.1.1.
Three blocks with scale=FALSE, scale.block=FALSE and scale.Y=FALSE, or scale.Y=TRUE with scale_y=true. Use block_weighting=none for unequal widths.

[Package source or manual](https://bmahieuoniris.r-universe.dev/MBAnalysis/doc/manual.html#MBPLS)

- Secondary: multiblock::mbpls + predict.mbpls 0.8.10 (`known-divergence`). The stock prediction method preprocesses the supplied query block independently.
  All eight stock held-out cells fail, maximum 1.02829 absolute and 53.0232 relative.

Three blocks with scale=FALSE, scale.block=FALSE and scale.Y=FALSE. Use block_weighting=none for unequal widths.
Held-out predictions.

Eight stock cells pass (1–2 responses and 2–3 components), maximum absolute 3.55e-15 and relative 4.56e-14. The four unequal-width default-weighting probes exceed budget. Elementwise atol 1e-12 + rtol 1e-10.
`benchmarks/cross_binding/tests/test_model_references.py:test_adapter_matches_its_declared_status`


### API and bindings

**C ABI (ABI 2):** [`n4m_estimators_mb_pls_fit`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/estimators/multiblock.h#L146). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`MBPLS(*, n_components=2, block_weighting='sqrt_width', solver='nipals', max_iter=500, tol=1e-06, standardize=False, scale_y=False, preset='none')`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L4367).

```python
from n4m.roles import MBPLS

model = MBPLS()
model.fit(X_train, y_train, blocks=blocks)
predictions = model.predict(X_new)
```

Use one sample per row. Put the corresponding measured responses in y_train. List the number of columns in each block. Keep the same columns for new samples in X_new.

**R (source-verified):** [`n4m_mb_pls(n_components = 2L, block_weighting = "sqrt_width", solver = "nipals", max_iter = 500L, tol = 1e-06, standardize = FALSE, scale_y = FALSE, preset = "none")`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L1289).

```r
library(n4m)
spec <- n4m_mb_pls()
fit <- n4m_estimator_fit(spec, X_train, y = y_train, blocks = block_sizes)
predictions <- predict(fit, X_new)
```

Use training and new spectra with the same columns in the same order. Match the response to the sample rows. Give the number of columns in each block.

**MATLAB / Octave (source-verified):** [`n4m.RolePipeline(steps, featureNames, options)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/RolePipeline.m).

```matlab
addpath('bindings/matlab');
step = struct('method_id', 'models.multiblock.mb_pls');
model = n4m.RolePipeline({step});
model.fit(X_train, y_train, struct('block_sizes', block_sizes));
predictions = model.predict(X_new);
model.close();
```

Use training and new spectra with the same columns in the same order. Match the response to the sample rows. Give the number of columns in each block.

**JavaScript / WASM (source-verified):** [`MBPLS.fit(X_train, y_train, { blocks })`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L4719).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const model = new n4m.MBPLS();
let predictions;
try {
  model.fit(X_train, y_train, { blocks });
  predictions = model.predict(X_new);
} finally {
  model.dispose();
}
```

Use matrices with rows, cols and a row-major Float64Array named data. Use one sample per row. Put the corresponding measured responses in y_train. List the number of columns in each block. Keep the same columns for new samples in X_new.

**Rust (source-verified):** [`n4m::roles::Estimator::new`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/rust/n4m/src/roles.rs).

```rust
use n4m::Context;
use n4m::roles::{Estimator, FitInputs};

let ctx = Context::new()?;
let id = "models.multiblock.mb_pls";
let inputs = FitInputs::new(x).y(y).blocks(&block_sizes);
let mut model = Estimator::new(&ctx, id, None)?;
model.fit(&ctx, &inputs)?;
let predictions = model.predict(&ctx, x_new)?;
```

Represent matrices with n4m::MatrixRef. x contains one sample per row. y holds the corresponding measured responses. List the column counts of successive blocks in block_sizes. Keep the same column order for new samples in x_new.

**Registry parity references** 📐

:::{card}
:class-card: external-refs

- 📐 **Primary** — MBAnalysis::MBPLS (R, established-package): Eight stock cells pass (1–2 responses and 2–3 components), maximum absolute 3.55e-15 and relative 4.56e-14. The four unequal-width default-weighting probes exceed budget. With scaled responses, four cells with two responses in different units pass, maximum absolute 3.42e-13 and relative 4.07e-14.. The native and published calls use the same calibration matrix.

- **Secondary** — multiblock::mbpls + predict.mbpls (R) · `known-divergence` · registered comparison: The stock prediction method preprocesses the supplied query block independently.

- **Parity evidence** — Eight stock cells pass (1–2 responses and 2–3 components), maximum absolute 3.55e-15 and relative 4.56e-14. The four unequal-width default-weighting probes exceed budget. Elementwise atol 1e-12 + rtol 1e-10. `benchmarks/cross_binding/tests/test_model_references.py:test_adapter_matches_its_declared_status`; protocol in [selector published references](../parity/selector_published_references.md). Timings and the per-case comparison are in the anchored campaign.

- **Parity evidence** — With scale_y=True, predictions for two responses match scale.Y=TRUE at 2 and 3 components. Elementwise atol 1e-12 + rtol 1e-10. `bindings/python/tests/test_catalog_mb_pls_profiles.py:test_scaled_responses_match_mbanalysis`; protocol in [selector published references](../parity/selector_published_references.md). Timings and the per-case comparison are in the anchored campaign.

:::

### Benchmarks

_This source page has no benchmark results. Qualified documentation builds add the recorded scenarios here._

---

_See also_: [benchmark overview](../benchmarks/overview.md) · [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)