# `pp_rolling_ball` — Rolling-ball morphological baseline correction

_Group_: **Baseline correction** · _C ABI_: `n4m_transform_rolling_ball_*`

## Description

Rolling-ball morphological baseline correction.

## Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `half_window` | `int` | `20` | Morphology radius for fixed windows. Match wm in R baseline. Minimum `1`. |
| `smooth_half_window` | `int` | `0` | Smoothing radius for fixed windows. Zero disables smoothing for truncated or extrapolated edges. Minimum `0`. |
| `edge_mode` | `enum` | `"truncate"` | Truncate by default, extrapolate linearly for pybaselines or use staggered windows including the right-edge indexing defect of R baseline. Values are `truncate`, `linear_extrapolate`, `staggered_recurrence`. |
| `radius_rule` | `enum` | `"fixed"` | Use fixed radii by default or channel-dependent radii for all passes as in Kneen and Annegarn. Values are `fixed`, `per_channel`. |
| `channel_half_widths` | `int_array` | `[]` | Optional integer radius per channel. An empty vector uses the 1996 energy formula with negative radii clipped to zero. Minimum `0`. Maximum `2147483647`. |
| `round_background` | `bool` | `false` | Optionally round the estimated background to the nearest integer, with ties to even, before subtraction. |
| `preset` | `enum` | `"none"` | `preset="kneen_1996"` sets `radius_rule=per_channel` and `round_background=true` (corrected 1996 listing). `preset="liland_2010"` sets `edge_mode=staggered_recurrence` (R baseline 1.3-7). Values are `none`, `kneen_1996`, `liland_2010`. |

### Presets

`preset="<id>"` applies the values below. Fixed values are the package's conventions; an explicit other value is refused. Defaults are package argument defaults that an explicit value overrides. An explicit value equal to the catalog default counts as unset under a preset; use `preset="none"` to run with explicit options only.

| Preset | Reference | Fixed | Defaults |
|---|---|---|---|
| `kneen_1996` | Kneen & Annegarn 1996 corrected listing (Free Pascal) | `radius_rule=per_channel`, `round_background=true` | — |
| `liland_2010` | R baseline 1.3-7 rollingBall | `edge_mode=staggered_recurrence` | — |

## API and bindings

**C ABI (ABI 2):** [`n4m_transform_rolling_ball_create`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/baseline.h#L151) · [`n4m_transform_rolling_ball_destroy`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/baseline.h#L154) · [`n4m_transform_rolling_ball_transform`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/baseline.h#L156). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`RollingBall(*, half_window=20, smooth_half_window=0, edge_mode='truncate', radius_rule='fixed', channel_half_widths=(), round_background=False, preset='none')`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L5917).

```python
from n4m.roles import RollingBall

model = RollingBall()
model.fit(X_train)
transformed = model.transform(X_new)
```

Use one sample per row. Keep the same columns for new samples in X_new.

**R (source-verified):** [`n4m_rolling_ball(half_window = 20L, smooth_half_window = 0L, edge_mode = "truncate", radius_rule = "fixed", channel_half_widths = c(), round_background = FALSE, preset = "none")`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L1569).

```r
library(n4m)
spec <- n4m_rolling_ball()
fit <- n4m_estimator_fit(spec, X_train)
transformed <- n4m_estimator_transform(fit, X_new)
```

Use training and new spectra with the same columns in the same order.

**MATLAB / Octave (source-verified):** [`n4m.RolePipeline(steps, featureNames, options)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/RolePipeline.m).

```matlab
addpath('bindings/matlab');
step = struct('method_id', 'preprocessing.baselines.rolling_ball');
model = n4m.RolePipeline({step});
model.fit(X_train, []);
transformed = model.transform(X_new);
model.close();
```

Use training and new spectra with the same columns in the same order.

**JavaScript / WASM (source-verified):** [`RollingBall.fit(X_train)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L6420).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const model = new n4m.RollingBall();
let transformed;
try {
  model.fit(X_train);
  transformed = model.transform(X_new);
} finally {
  model.dispose();
}
```

Use matrices with rows, cols and a row-major Float64Array named data. Use one sample per row. Keep the same columns for new samples in X_new.

**Rust (source-verified):** [`n4m::roles::Estimator::new`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/rust/n4m/src/roles.rs).

```rust
use n4m::Context;
use n4m::roles::{Estimator, FitInputs};

let ctx = Context::new()?;
let id = "preprocessing.baselines.rolling_ball";
let inputs = FitInputs::new(x);
let mut model = Estimator::new(&ctx, id, None)?;
model.fit(&ctx, &inputs)?;
let transformed = model.transform(&ctx, x_new)?;
```

Represent matrices with n4m::MatrixRef. x contains one sample per row. Keep the same column order for new samples in x_new.

## Explanations

### Bibliographic source

Kneen, M. A. and Annegarn, H. J. (1996). Algorithm for fitting XRF, SEM and PIXE X-ray
spectra backgrounds. Nuclear Instruments and Methods in Physics Research Section B 109-110,
209-213. [DOI](https://doi.org/10.1016/0168-583X(95)00908-6).

Liland, K. H., Almøy, T. and Mevik, B.-H. (2010). Optimal Choice of Baseline Correction for
Multivariate Calibration of Spectra. Applied Spectroscopy 64(9), 1007-1016.
[DOI](https://doi.org/10.1366/000370210792434350).

### Mathematical principle

Estimate a lower morphological envelope with a moving minimum followed by a moving maximum. Optionally smooth the envelope, then subtract it from the original spectrum.

For spectrum $x$ and fixed-radius neighbourhood $I_j$ at channel $j$, the opening is
$b_j=\max_{k\in I_j}\min_{\ell\in I_k}x_\ell$. The fixed-width default clips all windows at
the ends. Linear extrapolation extends the opened envelope before smoothing. The
variable-width mode uses one radius for each channel in all three passes. The Liland mode
uses inclusive interior radii, alternating edge spans for the running extrema, and a separate
right-edge running sum and edge denominators for smoothing.

### Appropriate uses

Subtract a smooth lower envelope to correct spectral background drift.

Use for slowly varying backgrounds under positive peaks. Choose a morphology window wider than the peaks to preserve them. Broad or overlapping bands can be absorbed into the estimated envelope.

### Limits and validation

The R primary matched exactly on 12 CLI and 10 paired in-n4a outputs. pybaselines passed all
13 CLI and 10 in-n4a comparisons, with maximum absolute differences 2.67e-15 and 1.78e-15.
The corrected Pascal harness under Free Pascal 3.2.2 matched all 1024 channels exactly on the
nonnegative integer fixture with 16-bit-safe sums. Its in-n4a route is inapplicable.

### Implementation

The generic rolling-ball transformer exposes the filter profiles, and it returns the
corrected spectrum after subtracting the estimated background. [Native
implementation](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/preprocessing/baselines/rolling_ball.c).

The primary is Liland's R baseline 1.3-7 `baseline.rollingBall`. Set `preset=liland_2010`,
`half_window=wm` and `smooth_half_window=ws`. Use finite spectra, both radii at least two and
at least `2 * max(wm, ws) + 2` channels. This preset reproduces the package's endpoint
recurrences. <a href="../divergence-register.html#rolling-ball-r-baseline-window-recurrence">Liland recurrence</a>.

To reproduce secondary pybaselines 1.2.1 `Baseline.rolling_ball`, use `radius_rule=fixed`,
`edge_mode=linear_extrapolate` and match its morphology and smoothing radii. <a href="../divergence-register.html#rolling-ball-pybaselines-extrapolate-edges">pybaselines endpoint extrapolation</a>.

Kneen and Annegarn's 1996 Pascal listing (pp. 210–211) is a CLI-only secondary. Its printed
minimum and maximum comparisons are inverted, a documentation defect that leaves the extrema
at their initial sentinels on the measured nonnegative counts. The printed width formula also
gives negative radii on channels 1–263. The corrected harness reverses both comparisons and
clamps negative radii to zero so the smoothing window is nonempty. Use `preset=kneen_1996`,
empty `channel_half_widths` and `round_background=true` to reproduce that harness. <a href="../divergence-register.html#rolling-ball-kneen-printed-comparisons">Printed Pascal listing defect</a>.

The ABI-2 implementation is the `n4m_transform_rolling_ball_*` lifecycle in libn4m.

### Sources and provenance

https://doi.org/10.1016/0168-583X(95)00908-6; https://pypi.org/project/pybaselines/; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/preprocessing/baselines/rolling_ball.c


---

_See also_: [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)