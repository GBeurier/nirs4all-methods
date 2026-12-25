# `robust_pls` — Robust PLS (Partial Robust M-regression)

_Group_: **Robust / weighted** · _Registry tolerance_: `1e-08`
 · _Parity reference_: **published reference, recorded draws** (chemometrics::prm (returned coefficients))

## Description

Robust PLS (Partial Robust M-regression, Serneels 2005)

### Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `n_components` | `int` | `2` | Number of latent components extracted (k). Minimum `1`. |
| `huber_k` | `double` | `0.0` | Tuning constant of the weight. 0 takes the published constant, 4 for prm, 1.345 for huber and 4.685 for tukey. The direct functions fit prm and need a value above 0. Minimum `0.0`. |
| `max_irls_iter` | `int` | `30` | Maximum IRLS reweighting iterations. Minimum `1`. |
| `center_x` | `bool` | `true` | Subtract the calibration centre of the spectra chosen by centring in the PRM profile. Residual IRLS uses means. |
| `scale_x` | `bool` | `false` | Divide each predictor by $1.4826$ times its median absolute deviation in the PRM profile. Residual IRLS uses standard deviations. |
| `center_y` | `bool` | `true` | Subtract the response’s calibration median in the PRM profile. Residual IRLS uses means. |
| `scale_y` | `bool` | `false` | Divide the response by $1.4826$ times its median absolute deviation in the PRM profile. Residual IRLS uses standard deviations. |
| `weighting` | `enum` | `"prm"` | Partial robust M regression or weighted PLS with Huber or Tukey residual weights. Each has its own constant huber_k. Values are `prm`, `huber`, `tukey`. |
| `tol` | `double` | `0.0` | Stop when the largest absolute weight change is at most this value. Zero runs the requested iteration count. Minimum `0`. |
| `centring` | `enum` | `"l1_median"` | Centre of the spectra and of the scores in the PRM profile, their L1 median or the median of each column. Values are `l1_median`, `column_median`. |
| `preset` | `enum` | `"none"` | chemometrics_1_4_4_l1m gives the default of R prm and chemometrics_1_4_4 its opt='median'. Both repeat the medians of the scores in column-major order, so the fit depends on the row order. Values are `none`, `chemometrics_1_4_4`, `chemometrics_1_4_4_l1m`. |

### Presets

`preset="<id>"` applies the values below. Fixed values are the package's conventions; an explicit other value is refused. Defaults are package argument defaults that an explicit value overrides. An explicit value equal to the catalog default counts as unset under a preset; use `preset="none"` to run with explicit options only.

| Preset | Reference | Fixed | Defaults |
|---|---|---|---|
| `chemometrics_1_4_4` | chemometrics 1.4.4 prm(opt='median') (score medians repeated in column-major order; the fit depends on the row order) | `centring=column_median`, `score_centring=recycled_medians` | `huber_k=4.0` |
| `chemometrics_1_4_4_l1m` | chemometrics 1.4.4 prm(opt='l1m'), the default of the package (L1 median repeated in column-major order; the package stops with an error for one component) | `score_centring=recycled_medians` | `huber_k=4.0` |

## Explanations

### Bibliographic source

Serneels, S., Croux, C., Filzmoser, P. & Van Espen, P. J. (2005). *Partial robust M-regression*. Chemometrics and Intelligent Laboratory Systems 79(1--2), 55--64. DOI [10.1016/j.chemolab.2005.04.007](https://doi.org/10.1016/j.chemolab.2005.04.007).

### Mathematical principle

The default robust path follows a partial robust M-regression style iteration: residual and leverage information update Fair robustness weights before weighted latent fits. Fair weights decay smoothly rather than clipping residual influence at the Huber threshold.

### Appropriate uses

Calibration containing moderate response or leverage contamination where robust residual weighting is justified.

### Limits and validation

The default PRM-style path uses Fair weights and huber_k is their tuning constant, 4 by default as published. Huber and Tukey weights are options. `chemometrics::prm` subtracts the medians of the scores in column-major order, so with two or more components its fit depends on the order of the rows. The default subtracts one L1 median from the scores, as published. `preset=chemometrics_1_4_4_l1m` agrees with the default of the package, `opt="l1m"`, and `preset=chemometrics_1_4_4` with `opt="median"`. The package stops its L1 median at 1e-8, so predictions agree within 1e-7 of the range of the target; with that minimum finished they agree within 1e-13. With `opt="l1m"` the package stops with an error for one component.

### Implementation

PRM centres the training spectra at their L1 median by default, the point with the least sum of distances to the rows, as the paper and `chemometrics::prm(opt="l1m")` do. Weiszfeld steps lengthened by the secant rule find it, to 1e-12 of the median distance. `centring="column_median"` takes the median of each column, as `opt="median"`. The scores are centred in the same way. The response is centred at its median. Both scale flags default to false. An enabled scale flag divides the corresponding columns by their MAD, with R's factor 1.4826 and unit scaling for zero MAD, before the L1 median. `center_x` and `center_y` turn the centring of the data off. The weighted latent fits reuse that preprocessing without re-centring. `huber_k` is the tuning constant of the weight; 0 takes the published one: 4 for PRM, 1.345 for Huber and 4.685 for Tukey weights.

### Sources and provenance

Current implementation: [cpp/src/core/extra_pls.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/extra_pls.cpp).

## Qualification

Primary reference: chemometrics::prm (returned coefficients) 1.4.4.
PRM on raw predictors and one response with scale_x=scale_y=FALSE and median centering, preset chemometrics_1_4_4. Use fairct=huber_k=4, max_irls_iter=30 and usesvd=FALSE.

[Package source or manual](https://rdrr.io/cran/chemometrics/man/prm.html)

- Secondary: chemometrics::prm(opt='l1m') 1.4.4 (`equivalent`). The default of the package, two or more components, preset chemometrics_1_4_4_l1m. pcaPP::l1median stops at 1e-8, so Newton steps finish its minimum in prm_l1m.R. The stock function stops with an error for one component.

- Secondary: chemometrics::prm(opt='l1m'), one median per score 1.4.4 (`equivalent`). The published method and default of n4m. The package code with dt <- sweep(T, 2, mt) in place of dt <- T - mt, a median for one score and the finished minimum of prm_l1m.R.

PRM on raw predictors and one response with scale_x=scale_y=FALSE and median centering, preset chemometrics_1_4_4. Use fairct=huber_k=4, max_irls_iter=30 and usesvd=FALSE.
The returned coefficient vector.

Six cells pass, maximum absolute 1.44e-15 and relative 1.76e-14. Elementwise atol 1e-12 + rtol 1e-10.
`benchmarks/cross_binding/tests/test_model_references.py:test_adapter_matches_its_declared_status`


### API and bindings

**C ABI (ABI 2):** [`n4m_estimators_robust_pls_fit`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/estimators/regression.h#L101). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`RobustPLS(*, n_components=2, huber_k=0, max_irls_iter=30, center_x=True, scale_x=False, center_y=True, scale_y=False, weighting='prm', tol=0, centring='l1_median', preset='none')`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L4887).

```python
from n4m.roles import RobustPLS

model = RobustPLS()
model.fit(X_train, y_train)
predictions = model.predict(X_new)
```

Use one sample per row. Put the corresponding measured responses in y_train. Keep the same columns for new samples in X_new.

**R (source-verified):** [`n4m_robust_pls(n_components = 2L, huber_k = 0.0, max_irls_iter = 30L, center_x = TRUE, scale_x = FALSE, center_y = TRUE, scale_y = FALSE, weighting = "prm", tol = 0.0, centring = "l1_median", preset = "none")`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L1381).

```r
library(n4m)
spec <- n4m_robust_pls()
fit <- n4m_estimator_fit(spec, X_train, y = y_train)
predictions <- predict(fit, X_new)
```

Use training and new spectra with the same columns in the same order. Match the response to the sample rows.

**MATLAB / Octave (source-verified):** [`n4m.RolePipeline(steps, featureNames, options)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/RolePipeline.m).

```matlab
addpath('bindings/matlab');
step = struct('method_id', 'models.regularized.robust_pls');
model = n4m.RolePipeline({step});
model.fit(X_train, y_train);
predictions = model.predict(X_new);
model.close();
```

Use training and new spectra with the same columns in the same order. Match the response to the sample rows.

**JavaScript / WASM (source-verified):** [`RobustPLS.fit(X_train, y_train)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L5330).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const model = new n4m.RobustPLS();
let predictions;
try {
  model.fit(X_train, y_train);
  predictions = model.predict(X_new);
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
let id = "models.regularized.robust_pls";
let inputs = FitInputs::new(x).y(y);
let mut model = Estimator::new(&ctx, id, None)?;
model.fit(&ctx, &inputs)?;
let predictions = model.predict(&ctx, x_new)?;
```

Represent matrices with n4m::MatrixRef. x contains one sample per row. y holds the corresponding measured responses. Keep the same column order for new samples in x_new.

**Python function:** [`robust_pls(X, y, *, huber_k: float = 4.0, max_irls_iter: int = 30, n_components: int = 2, center_x: bool | None = None, scale_x: bool | None = False, center_y: bool | None = None, scale_y: bool | None = False)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/_impl/native.py#L8788). Import it with `from n4m.estimators.regression.robust import robust_pls`. It has the parameters of this signature and not those of the table.

**Registry parity references** 📐

:::{card}
:class-card: external-refs

- 📐 **Primary** — chemometrics::prm (returned coefficients) (R, authors-code): Six cells pass, maximum absolute 1.44e-15 and relative 1.76e-14.. The native and published calls use the same calibration matrix.

- **Secondary** — chemometrics::prm(opt='l1m') (R) · `equivalent` · registered comparison: The default of the package, two or more components, preset chemometrics_1_4_4_l1m. pcaPP::l1median stops at 1e-8, so Newton steps finish its minimum in prm_l1m.R. The stock function stops with an error for one component.

- **Secondary** — chemometrics::prm(opt='l1m'), one median per score (R) · `equivalent` · registered comparison: The published method and default of n4m. The package code with dt <- sweep(T, 2, mt) in place of dt <- T - mt, a median for one score and the finished minimum of prm_l1m.R.

- **Parity evidence** — Six cells pass, maximum absolute 1.44e-15 and relative 1.76e-14. Elementwise atol 1e-12 + rtol 1e-10. `benchmarks/cross_binding/tests/test_model_references.py:test_adapter_matches_its_declared_status`; protocol in [selector published references](../parity/selector_published_references.md). Timings and the per-case comparison are in the anchored campaign.

:::

### Benchmarks

_This source page has no benchmark results. Qualified documentation builds add the recorded scenarios here._

---

_See also_: [benchmark overview](../benchmarks/overview.md) · [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)