# `mb_pls_standardized_simpls` — Multi-block PLS with standardized SIMPLS

_Group_: **Multi-block / cross-modal** · _Registry tolerance_: `1e-10`
 · _Parity reference_: **published reference, recorded draws** (MBAnalysis::MBPLS)

## Description

MB-PLS with standardized SIMPLS

> **Registry note** — Stock MBAnalysis::MBPLS fit and predict on the matched block-scaling profile.

### Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `n_components` | `int` | `2` | Number of latent components extracted (k). Minimum `1`. |
| `scale_y` | `bool` | `false` | Divide each centred response by its calibration sample standard deviation (denominator n-1, one for a constant response) before the fit, and give coefficients and predictions in the original units. It changes only fits with several responses. |
| `preset` | `enum` | `"none"` | mbanalysis_2_1_1 uses NIPALS deflation. multiblock_0_8_10 centers and scales each query batch using its own sample statistics. Values are `none`, `multiblock_0_8_10`, `mbanalysis_2_1_1`. |

### Presets

`preset="<id>"` applies the values below. Fixed values are the package's conventions; an explicit other value is refused. Defaults are package argument defaults that an explicit value overrides. An explicit value equal to the catalog default counts as unset under a preset; use `preset="none"` to run with explicit options only.

| Preset | Reference | Fixed | Defaults |
|---|---|---|---|
| `multiblock_0_8_10` | multiblock 0.8.10 predict.mbpls with independent query centering and scaling | `query_scope=query_standardized` | — |
| `mbanalysis_2_1_1` | MBAnalysis 2.1.1 MBPLS with standardized predictors, square root block widths and NIPALS deflation | `deflation=nipals` | — |

## Explanations

### Bibliographic source

Westerhuis, J. A., Kourti, T. & MacGregor, J. F. (1998). *Analysis of multiblock and hierarchical PCA and PLS models*. Journal of Chemometrics 12(5), 301–321, https://doi.org/10.1002/(SICI)1099-128X(199809/10)12:5%3C301::AID-CEM515%3E3.0.CO;2-S. The paper shows that multiblock PLS results can be computed from standard PLS on the concatenated blocks when the same variable scalings are applied; the block scaling and the SIMPLS solver (de Jong (1993), *SIMPLS: an alternative approach to partial least squares regression*, Chemometrics and Intelligent Laboratory Systems 18(3), 251–263, https://doi.org/10.1016/0169-7439(93)85002-X) are choices of this profile.

Reference implementations: R `multiblock::mbpls` 0.8.10, Liland (2025), *multiblock: Multiblock Data Fusion in Statistics and Machine Learning*, R package version 0.8.10, https://CRAN.R-project.org/package=multiblock, which supports Smilde, Næs & Liland, *Multiblock Data Fusion in Statistics and Machine Learning*, Wiley, https://doi.org/10.1002/9781119600978; Python `mbpls` 1.0.3, Baum & Vermue (2019), *Multiblock PLS: Block dependent prediction modeling for Python*, Journal of Open Source Software 4(34), 1190, https://doi.org/10.21105/joss.01190; R `ade4::mbpls` 1.7.24, Bougeard & Dray (2018), *Supervised Multiblock Analysis in R with the ade4 Package*, Journal of Statistical Software 86(1), https://doi.org/10.18637/jss.v086.i01; R `MBAnalysis::MBPLS` 2.1.1, Mahieu, Tchandao Mangamana, Vigneau & Cariou (2025), *MBAnalysis: Multiblock Exploratory and Predictive Data Analysis*, R package version 2.1.1, https://CRAN.R-project.org/package=MBAnalysis.

### Mathematical principle

On the calibration rows, center each predictor column and divide it by its sample standard deviation (a constant column keeps scale one), divide each block by the square root of its column count, concatenate the blocks, center the responses (they are not scaled) and fit SIMPLS on the concatenation. Super scores, X weights and regression coefficients are then those of the single-block PLS; block weights and block scores are by-products that this profile does not return. The model is stored as an affine predictor in the original feature coordinates, and the same calibration transformation applies to every prediction batch.

### Appropriate uses

Joint calibration with blocks of different widths and units, such as spectral ranges or different instruments. Use fixed, explicitly declared feature order and block widths.

### Limits and validation

Preserve the block partition and calibration fit scope; the block sizes must sum to the number of columns. The component count depends on calibration rank. A match with this profile does not establish equivalence to other MB-PLS weighting or deflation rules.

The default fits SIMPLS. With several responses, MBAnalysis 2.1.1 uses NIPALS-style deflation, which can change predictions from the second component onward. The `mbanalysis_2_1_1` preset reproduces this reference variant with the same calibration scaling. The held-out check measures both fits.

### Implementation

The generic `models.multiblock.mb_pls_standardized_simpls` role (Python `n4m.roles.MBPLSStandardizedSIMPLS`, parameter `n_components`, default 2) uses `n4m_estimators_mb_pls_fit` with predictor standardization and the SIMPLS solver; the block widths are an input of the fit. It stores an affine predictor in the original feature coordinates (coefficients and intercept), in `cpp/src/core/mb_pls.cpp`; the unscaled sibling `models.multiblock.mb_pls` shares the code with `scale_x` off.

### Sources and provenance

https://doi.org/10.1002/(SICI)1099-128X(199809/10)12:5%3C301::AID-CEM515%3E3.0.CO;2-S; https://doi.org/10.1016/0169-7439(93)85002-X; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/mb_pls.cpp

## Qualification

Primary reference: MBAnalysis::MBPLS 2.1.1.
One response and three equal or unequal-width blocks. Use scale=TRUE, scale.block=TRUE and scale.Y=FALSE. Several responses and scale.Y=TRUE need preset=mbanalysis_2_1_1, with scale_y=true for the second.

[Package source or manual](https://bmahieuoniris.r-universe.dev/MBAnalysis/doc/manual.html#MBPLS)

- Secondary: multiblock::mbpls + predict.mbpls 0.8.10 (`known-divergence`). The stock prediction method preprocesses the supplied query block independently.
  All eight stock held-out cells fail, maximum 1.65752 absolute and 7.41732 relative.

One response and three equal or unequal-width blocks. Use scale=TRUE, scale.block=TRUE and scale.Y=FALSE.
Held-out predictions.

Four PLS1 cells pass, maximum absolute 2.22e-15 and relative 6.68e-14. All four PLS2 probes exceed budget. Elementwise atol 1e-12 + rtol 1e-10.
`bindings/python/tests/test_catalog_mb_pls_profiles.py:test_standardized_mb_pls_matches_mbanalysis_pls1`


### API and bindings

**C ABI:** no standalone exported symbol is declared for this method.

**Python (source-verified):** [`MBPLSStandardizedSIMPLS(*, n_components=2, scale_y=False, preset='none')`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L4255).

```python
from n4m.roles import MBPLSStandardizedSIMPLS

model = MBPLSStandardizedSIMPLS()
model.fit(X_train, y_train, blocks=blocks)
predictions = model.predict(X_new)
```

Use one sample per row. Put the corresponding measured responses in y_train. List the number of columns in each block. Keep the same columns for new samples in X_new.

**R (source-verified):** [`n4m_mb_pls_standardized_simpls(n_components = 2L, scale_y = FALSE, preset = "none")`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L1269).

```r
library(n4m)
spec <- n4m_mb_pls_standardized_simpls()
fit <- n4m_estimator_fit(spec, X_train, y = y_train, blocks = block_sizes)
predictions <- predict(fit, X_new)
```

Use training and new spectra with the same columns in the same order. Match the response to the sample rows. Give the number of columns in each block.

**MATLAB / Octave (source-verified):** [`n4m.RolePipeline(steps, featureNames, options)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/RolePipeline.m).

```matlab
addpath('bindings/matlab');
step = struct('method_id', 'models.multiblock.mb_pls_standardized_simpls');
model = n4m.RolePipeline({step});
model.fit(X_train, y_train, struct('block_sizes', block_sizes));
predictions = model.predict(X_new);
model.close();
```

Use training and new spectra with the same columns in the same order. Match the response to the sample rows. Give the number of columns in each block.

**JavaScript / WASM (source-verified):** [`MBPLSStandardizedSIMPLS.fit(X_train, y_train, { blocks })`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L4619).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const model = new n4m.MBPLSStandardizedSIMPLS();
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
let id = "models.multiblock.mb_pls_standardized_simpls";
let inputs = FitInputs::new(x).y(y).blocks(&block_sizes);
let mut model = Estimator::new(&ctx, id, None)?;
model.fit(&ctx, &inputs)?;
let predictions = model.predict(&ctx, x_new)?;
```

Represent matrices with n4m::MatrixRef. x contains one sample per row. y holds the corresponding measured responses. List the column counts of successive blocks in block_sizes. Keep the same column order for new samples in x_new.

**Registry parity references** 📐

:::{card}
:class-card: external-refs

- 📐 **Primary** — MBAnalysis::MBPLS (R, established-package): Four PLS1 cells pass, maximum absolute 2.22e-15 and relative 6.68e-14. All four PLS2 probes exceed budget. With the preset and scaled responses, four cells with two responses in different units pass, maximum absolute 4.27e-13 and relative 4.15e-14.. The native and published calls use the same calibration matrix.

- **Secondary** — multiblock::mbpls + predict.mbpls (R) · `known-divergence` · registered comparison: The stock prediction method preprocesses the supplied query block independently.

- **Parity evidence** — Four PLS1 cells pass, maximum absolute 2.22e-15 and relative 6.68e-14. All four PLS2 probes exceed budget. Elementwise atol 1e-12 + rtol 1e-10. `bindings/python/tests/test_catalog_mb_pls_profiles.py:test_standardized_mb_pls_matches_mbanalysis_pls1`; protocol in [selector published references](../parity/selector_published_references.md). Timings and the per-case comparison are in the anchored campaign.

- **Parity evidence** — With scale_y=True, predictions for two responses match scale.Y=TRUE at 2 and 3 components. Elementwise atol 1e-12 + rtol 1e-10. `bindings/python/tests/test_catalog_mb_pls_profiles.py:test_scaled_responses_match_mbanalysis`; protocol in [selector published references](../parity/selector_published_references.md). Timings and the per-case comparison are in the anchored campaign.

:::

### Benchmarks

_This source page has no benchmark results. Qualified documentation builds add the recorded scenarios here._

---

_See also_: [benchmark overview](../benchmarks/overview.md) · [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)