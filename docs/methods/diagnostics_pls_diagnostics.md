# `pls_diagnostics` — n4m.metrics.diagnostics.pls_diagnostics

_Namespace_: **`n4m.metrics.diagnostics`** · _Fully-qualified_: `n4m.metrics.diagnostics.pls_diagnostics` · _Catalog id_: `diagnostics.pls_diagnostics`

## API surface

**C ABI:** [`n4m_metrics_pls_diagnostics_compute`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/metrics.h#L925). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`PLSDiagnostics(*, n_components=2, center_x=True, scale_x=True, center_y=True, scale_y=True, score_scale='centered_variance', residual_scale='calibration')`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L3274).

```python
from n4m.roles import PLSDiagnostics

result = PLSDiagnostics().run(X, y, X_target=X_target)
```

Use one sample per row. Put the corresponding measured responses in y. Use calibration spectra in X and new spectra in X_target.

**R (source-verified):** [`n4m_pls_diagnostics(n_components = 2L, center_x = TRUE, scale_x = TRUE, center_y = TRUE, scale_y = TRUE, score_scale = "centered_variance", residual_scale = "calibration")`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L1101).

```r
library(n4m)
spec <- n4m_pls_diagnostics()
result <- n4m_run(spec, X, y = y, X_target = X_target)
```

Use one row per sample and one column per feature. Match the response to the sample rows. Supply target spectra on the same grid.

**MATLAB / Octave (source-verified):** [`n4m.procedure(method_id, X, params, reference, Y, aux, outputFormat)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/procedure.m).

```matlab
addpath('bindings/matlab');
result = n4m.procedure('diagnostics.pls_diagnostics', X, struct(), X_target, y);
```

Use one row per sample and one column per feature. Match the response to the sample rows. Supply target spectra on the same grid.

**JavaScript / WASM (source-verified):** [`PLSDiagnostics.run(X, y, { XTarget: X_target })`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L3447).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const result = new n4m.PLSDiagnostics().run(X, y, { XTarget: X_target });
```

Use matrices with rows, cols and a row-major Float64Array named data. Use one sample per row. Put the corresponding measured responses in y. Use calibration spectra in X and new spectra in X_target.

**Rust (source-verified):** [`n4m::roles::run_procedure`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/rust/n4m/src/roles.rs).

```rust
use n4m::Context;
use n4m::roles::{FitInputs, run_procedure};

let ctx = Context::new()?;
let id = "diagnostics.pls_diagnostics";
let inputs = FitInputs::new(x).y(y).x_target(x_target);
let result = run_procedure(&ctx, id, None, &inputs)?;
let t2 = result.double_matrix("t2")?;
let q = result.double_matrix("q")?;
```

Represent matrices with n4m::MatrixRef. x contains one sample per row. y holds the corresponding measured responses. Use reference samples in x and samples to monitor in x_target.

### Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `n_components` | `int` | `2` | Number of latent components extracted (k). Minimum `1`. |
| `center_x` | `bool` | `true` | Subtract the column mean of X before fitting. |
| `scale_x` | `bool` | `true` | Standardize X columns to unit variance before fitting. |
| `center_y` | `bool` | `true` | Subtract the column mean of y before fitting. |
| `scale_y` | `bool` | `true` | Standardize y columns to unit variance before fitting. |
| `score_scale` | `enum` | `"centered_variance"` | Normalize each squared score by the centred calibration variance or by its uncentred second moment. Values are `centered_variance`, `uncentered_second_moment`. |
| `residual_scale` | `enum` | `"calibration"` | Report DModX normalized by calibration residuals or the Euclidean reconstruction distance $\sqrt Q$. Values are `calibration`, `orthogonal_distance`. |

## Explanations

### Bibliographic source

Hotelling, H. (1931). The generalization of Student's ratio. The Annals of Mathematical
Statistics 2(3), 360-378. [DOI](https://doi.org/10.1214/aoms/1177732979).

Jackson, J. E., Mudholkar, G. S. (1979). Control Procedures for Residuals Associated With
Principal Component Analysis. Technometrics 21(3), 341-349.
[DOI](https://doi.org/10.1080/00401706.1979.10489779).

Wold, S., Sjöström, M., Eriksson, L. (2001). PLS-regression: a basic tool of chemometrics.
Chemometrics and Intelligent Laboratory Systems 58(2), 109-130.
[DOI](https://doi.org/10.1016/S0169-7439(01)00155-1).

### Mathematical principle

Use a fitted PLS projection to compute score-space leverage and predictor reconstruction error. The scores use their declared calibration scale and the residual distances can be expressed relative to the calibration reconstruction error.

For a model-space row $x$, score row $t$ and reconstruction loading matrix $P$, compute
$Q=\|x-tP^\top\|_2^2$. The score distance is $T^2=\sum_a t_a^2/s_a^2$. With $n_c$ calibration
rows, `centered_variance` uses $s_a^2=\sum_i(t_{ia}-\bar t_a)^2/(n_c-1)$ and
`uncentered_second_moment` uses $s_a^2=\sum_i t_{ia}^2/(n_c-1)$.

For $k$ directions and calibration residual sum $Q_c$, default DModX is
$\sqrt{Q(n_c-k-1)/Q_c}$. With `orthogonal_distance` the DModX field contains $\sqrt Q$.

### Appropriate uses

Detect unusual leverage or lack of spectral fit relative to a calibrated PLS model.

Use these model-relative diagnostics to evaluate calibration spectra or independent
observations at a fixed component count. The generic procedure fits on X and Y and scores X
unless you supply independent spectra as `X_target`. Its default DModX requires more channels
than latent directions and at least two more calibration rows than directions. A degenerate
calibration residual scale makes DModX undefined. No limits are computed.
Use [PLS monitoring](pls_monitoring.md) for limits and alarms.

### Limits and validation

Six comparisons of T² and Q with mdatools 0.15.0 gave a maximum absolute difference 2.84e-14 and
maximum relative difference 1.52e-14. The analytic check also validates DModX against
an orthogonal two-channel calibration design.

### Implementation

The generic procedure fits on calibration X and Y and applies the chosen statistics to X or
X_target. The direct fitted-model diagnostic retains its default conventions. [Native
implementation](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/estimator/procedures.cpp).

The generic n4m procedure fits regression PLS by NIPALS. The stock R mdatools 0.15.0
SIMPLS statistic check extracts Q and T² from `pls` and `predict.pls` on single-response
data. On the uncentered, unscaled case use `score_scale=uncentered_second_moment`.
The calibration-normalized DModX is covered by a rank-one analytic witness.

### Sources and provenance

https://doi.org/10.1214/aoms/1177732979; https://doi.org/10.1080/00401706.1979.10489779; https://doi.org/10.1016/S0169-7439(01)00155-1; https://doi.org/10.1016/j.chemolab.2020.103937; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/pls_diagnostics.cpp

## Qualification

Primary reference: mdatools::pls and predict.pls (direct Q and T2) 0.15.0.
Direct mdatools Q and T2 on single-response centered/unscaled, centered/scaled and uncentered/unscaled calibration and held-out data. The uncentered profile uses score_scale=uncentered_second_moment. Partial output: Q and T2 only. Calibration-normalized DModX has no mdatools field (register pls-diagnostics-mdatools-dmodx).

Orthogonal signal and residual columns and independent query rows.

atol 1e-12 + rtol 1e-10.
`benchmarks/cross_binding/tests/test_pls_diagnostic_witnesses.py:test_pls_dmodx_rank_one`

## Catalog note

Fits PLS on calibration X and Y and scores X_target when supplied. Returns Hotelling T2, squared predictor residual Q and DModX normalized by calibration residuals. Direct mdatools Q and T2 on single-response centered/unscaled, centered/scaled and uncentered/unscaled calibration and held-out data. The uncentered profile uses score_scale=uncentered_second_moment. Six direct distance checks, maximum absolute 2.84e-14 and relative 1.52e-14.


_See also_: [methods index](index.md).