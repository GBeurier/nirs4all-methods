# `pp_norris_williams` — Norris–Williams segment-gap derivative

_Group_: **Preprocessing** · _C ABI_: `n4m_transform_norris_williams_*`

## Description

Estimate spectral derivatives after suppressing high-frequency noise with a moving average.

## Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `segment` | `int` | `5` | Odd number of channels in the moving mean. Minimum `1`. |
| `gap` | `int` | `5` | Half-distance in channels for centred differences and repeated smoothing, odd point span for the fused stencil, or channels between separated segments. Minimum `1`. |
| `derivative_order` | `int` | `1` | Use 1 for the first derivative or 2 for the second. |
| `delta` | `double` | `1.0` | Channel spacing in axis units. The chemotools preset has a different normalization. |
| `formulation` | `enum` | `"centered_gap"` | The default `centered_gap` follows Yang, Pan and Zhang (2019, §2.3, doi 10.4236/ajac.2019.105013) and requires at least twice the gap in channels. The alternatives use repeated smoothing with replicated edges, a fused stencil or valid segment differences. Values are `smooth_then_difference`, `fused_gap_stencil`, `separated_segments`, `centered_gap`. |
| `preset` | `enum` | `"none"` | `preset="chemotools"` sets `formulation=fused_gap_stencil` (chemotools c7a5309). `preset="prospectr"` sets `formulation=separated_segments` (prospectr 0.2.8). Values are `none`, `chemotools`, `prospectr`. |

### Presets

`preset="<id>"` applies the values below. Fixed values are the package's conventions; an explicit other value is refused. Defaults are package argument defaults that an explicit value overrides. An explicit value equal to the catalog default counts as unset under a preset; use `preset="none"` to run with explicit options only.

| Preset | Reference | Fixed | Defaults |
|---|---|---|---|
| `chemotools` | chemotools NorrisWilliams c7a5309 | `formulation=fused_gap_stencil` | — |
| `prospectr` | prospectr 0.2.8 gapDer | `formulation=separated_segments` | — |

## API and bindings

**C ABI:** [`n4m_transform_norris_williams_create`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/smoothing.h#L127) · [`n4m_transform_norris_williams_destroy`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/smoothing.h#L130) · [`n4m_transform_norris_williams_transform`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/smoothing.h#L132). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`NorrisWilliams(*, segment=5, gap=5, derivative_order=1, delta=1, formulation='centered_gap', preset='none')`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L6367).

```python
from n4m.roles import NorrisWilliams

model = NorrisWilliams()
model.fit(X_train)
transformed = model.transform(X_new)
```

Use one sample per row. Keep the same columns for new samples in X_new.

**R (source-verified):** [`n4m_norris_williams(segment = 5L, gap = 5L, derivative_order = 1L, delta = 1.0, formulation = "centered_gap", preset = "none")`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L1651).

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

**JavaScript / WASM (source-verified):** [`NorrisWilliams.fit(X_train)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L6851).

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

Norris & Williams (1984), *Optimization of mathematical treatments of raw near-infrared signal in the measurement of protein in hard red spring wheat. I. Influence of particle size*, [Cereal Chemistry 61(2), 158–165](https://www.cerealsgrains.org/publications/cc/backissues/1984/Documents/chem61_158.pdf).

### Mathematical principle

By default, smooth each row once with a moving mean of `segment` channels, shortening it at the ends. For gap $g$ and spacing $\delta$, the interior derivative is $(S_{j+g}-S_{j-g})/(2g\delta)$. Use one-sided differences at the ends. For order 2 repeat the difference step.

### Appropriate uses

Traditional NIR pretreatment for attenuating noise while removing offsets or linear background and sharpening broad bands.

### Limits and validation

Only `separated_segments` shortens the output. The default needs at least `2 * gap` channels. With `preset="chemotools"` (revision c7a5309), the first difference divides by `gap` although the points are `gap - 1` channels apart. At gap 5 a unit slope gives 0.8 in the interior. These values do not give derivatives in physical units.

### Implementation

For `preset="prospectr"`, take differences between nonoverlapping segment means. The separation of their centres is `segment + gap` channels.

### Sources and provenance

https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/preprocessing/derivatives/norris_williams.c

## Qualification

Comparison with [chemotools.derivative.NorrisWilliams c7a53094c3b4ec789e3e4985c5bea95870426298](https://github.com/paucablop/chemotools/blob/c7a53094c3b4ec789e3e4985c5bea95870426298/chemotools/derivative/_norris_william.py).

The comparison used `preset="chemotools"` with replicated edges. It covered orders 1 and 2 at gaps 5 and 7 respectively.


---

_See also_: [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)