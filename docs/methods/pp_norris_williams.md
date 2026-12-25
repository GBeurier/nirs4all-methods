# `pp_norris_williams` — Norris–Williams segment-gap derivative

_Group_: **Preprocessing** · _C ABI_: `n4m_transform_norris_williams_*`

## Description

Segment smoothing followed by gap finite differences.

## Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `segment` | `int` | `5` | Odd number of channels in the moving mean. Minimum `1`. |
| `gap` | `int` | `5` | Half-distance in channels for centred differences and repeated smoothing, odd point span for the fused stencil, or channels between separated segments. Minimum `1`. |
| `derivative_order` | `int` | `1` | First or second derivative. Minimum `0`. Maximum `2`. |
| `delta` | `double` | `1.0` | Spacing between adjacent spectral channels in axis units. |
| `formulation` | `enum` | `"centered_gap"` | The default `centered_gap` follows Yang, Pan and Zhang (2019, §2.3, doi 10.4236/ajac.2019.105013) and requires at least twice the gap in channels. The alternatives use repeated smoothing with replicated edges, a fused stencil or valid segment differences. Values are `smooth_then_difference`, `fused_gap_stencil`, `separated_segments`, `centered_gap`. |
| `preset` | `enum` | `"none"` | `preset="chemotools"` sets `formulation=fused_gap_stencil` (chemotools c7a5309). `preset="prospectr"` sets `formulation=separated_segments` (prospectr 0.2.8). Values are `none`, `chemotools`, `prospectr`. |

### Presets

`preset="<id>"` applies the values below. Fixed values are the package's conventions; an explicit other value is refused. Defaults are package argument defaults that an explicit value overrides. An explicit value equal to the catalog default counts as unset under a preset; use `preset="none"` to run with explicit options only.

| Preset | Reference | Fixed | Defaults |
|---|---|---|---|
| `chemotools` | chemotools NorrisWilliams c7a5309 | `formulation=fused_gap_stencil` | — |
| `prospectr` | prospectr 0.2.8 gapDer | `formulation=separated_segments` | — |

## API and bindings

**C ABI (ABI 2):** [`n4m_transform_norris_williams_create`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/smoothing.h#L127) · [`n4m_transform_norris_williams_destroy`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/smoothing.h#L130) · [`n4m_transform_norris_williams_transform`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/smoothing.h#L132). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`NorrisWilliams(*, segment=5, gap=5, derivative_order=1, delta=1, formulation='centered_gap', preset='none')`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L5881).

```python
from n4m.roles import NorrisWilliams

model = NorrisWilliams()
model.fit(X_train)
transformed = model.transform(X_new)
```

Use one sample per row. Keep the same columns for new samples in X_new.

**R (source-verified):** [`n4m_norris_williams(segment = 5L, gap = 5L, derivative_order = 1L, delta = 1.0, formulation = "centered_gap", preset = "none")`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L1573).

```r
library(n4m)
spec <- n4m_norris_williams()
fit <- n4m_estimator_fit(spec, X_train)
transformed <- n4m_estimator_transform(fit, X_new)
```

Use training and new spectra with the same columns in the same order.

**MATLAB / Octave (source-verified):** [`n4m.RolePipeline(steps, featureNames, options)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/RolePipeline.m).

```matlab
addpath('bindings/matlab');
step = struct('method_id', 'preprocessing.derivatives.norris_williams');
model = n4m.RolePipeline({step});
model.fit(X_train, []);
transformed = model.transform(X_new);
model.close();
```

Use training and new spectra with the same columns in the same order.

**JavaScript / WASM (source-verified):** [`NorrisWilliams.fit(X_train)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L6426).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const model = new n4m.NorrisWilliams();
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
let id = "preprocessing.derivatives.norris_williams";
let inputs = FitInputs::new(x);
let mut model = Estimator::new(&ctx, id, None)?;
model.fit(&ctx, &inputs)?;
let transformed = model.transform(&ctx, x_new)?;
```

Represent matrices with n4m::MatrixRef. x contains one sample per row. Keep the same column order for new samples in x_new.

## Explanations

### Bibliographic source

Norris & Williams (1984), *Optimization of mathematical treatments of raw near-infrared signal in the measurement of protein in hard red spring wheat*, Cereal Chemistry 61, 158–165 (bibliographic record: https://www.cerealsgrains.org/publications/cc/backissues/1984/Documents/61_158.pdf).

### Mathematical principle

Each row is first averaged in non-overlapping or sliding segments of length `segment`; first or second finite differences are then taken between segment means separated by `gap`, scaled by `delta`. Smoothing precedes differentiation.

### Appropriate uses

Traditional NIR pretreatment for attenuating noise while removing offsets or linear background and sharpening broad bands.

### Limits and validation

Segment and gap are channel counts and assume a uniform grid. The output loses edge positions, large gaps blur narrow bands, and differentiation still amplifies residual noise.

### Implementation

`n4m.transform.smoothing.NorrisWilliams` uses `n4m_transform_norris_williams_*`; segment averaging and gap derivatives are in `preprocessing/derivatives/norris_williams.c`.

The ABI-2 implementation is the `n4m_transform_norris_williams_*` lifecycle in libn4m.

### Sources and provenance

https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/preprocessing/derivatives/norris_williams.c; https://www.cerealsgrains.org/publications/cc/backissues/1984/Documents/61_158.pdf

## Qualification

Primary reference: chemotools.derivative.NorrisWilliams c7a53094c3b4ec789e3e4985c5bea95870426298.
preset=chemotools, nearest edges: (segment, gap, derivative_order) = (3, 5, 1) and (5, 7, 2), on three widths each. Segment one is outside the measured chemotools domain. Physical spacing is a unit conversion after the dedicated stencil.

[Package source or manual](https://github.com/paucablop/chemotools/blob/c7a53094c3b4ec789e3e4985c5bea95870426298/chemotools/derivative/_norris_william.py)

preset=chemotools; segment=window_length; gap=gap_size; derivative_order=deriv; delta converts channel differences to physical units. 6/6 portable CLI cells within atol 1e-12 + rtol 1e-10. Maximum absolute 2.22045e-15 and relative 1.04551e-11.

- Secondary: prospectr::gapDer 0.2.8 (`equivalent-on-domain`). Trimmed finite differences of nonoverlapping boxcar averages, with matching odd gap and segment.
  9/9 portable CLI cells within atol 1e-12 + rtol 1e-10. Maximum absolute 1.77636e-15 and relative 2.39061e-12.

preset=chemotools, nearest edges: (segment, gap, derivative_order) = (3, 5, 1) and (5, 7, 2), on three widths each. Segment one is outside the measured chemotools domain. Physical spacing is a unit conversion after the dedicated stencil.
Full row width after nearest-edge convolution.

6/6 portable CLI cells within atol 1e-12 + rtol 1e-10. Maximum absolute 2.22045e-15 and relative 1.04551e-11.
`benchmarks/cross_binding/tests/test_s17a_published.py:test_published_profile`


---

_See also_: [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)