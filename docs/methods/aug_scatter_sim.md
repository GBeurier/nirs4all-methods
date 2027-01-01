# `aug_scatter_sim` — MSC-style affine scatter simulation

_Group_: **Augmentation** · _C ABI_: `n4m_augmentation_scatter_sim_msc_*`

## Description

Add global offsets and gains to test robustness to spectrally uniform scatter.

## Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `a_low` | `double` | `-0.05` | Lower bound on the additive scatter offset. |
| `a_high` | `double` | `0.05` | Upper bound on the additive scatter offset. |
| `b_low` | `double` | `0.9` | Lower bound on the multiplicative scatter factor. |
| `b_high` | `double` | `1.1` | Upper bound on the multiplicative scatter factor. |
| `seed` | `int` (optional) | `0` | Seed that makes random draws reproducible. Minimum `0`. |
| `reference` | `double_array` | `[]` | Optional training reference r, one value per channel. Empty uses each spectrum. For global mean use GroupMeans on one training group and reuse its means row. |

A parameter that a call leaves unset (`None` in Python, `NULL` in R) takes the default of this table.

## API and bindings

**C ABI:** [`n4m_augmentation_scatter_sim_msc_apply`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/augmentation/scattering.h#L17) · [`n4m_augmentation_scatter_sim_msc_create`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/augmentation/scattering.h#L13) · [`n4m_augmentation_scatter_sim_msc_destroy`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/augmentation/scattering.h#L20). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`ScatterSimMSC(*, a_low=-0.05, a_high=0.05, b_low=0.9, b_high=1.1, seed=None, reference=())`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L2227).

```python
from n4m.roles import ScatterSimMSC

X_aug = ScatterSimMSC().augment(X_train)
```

Use one sample per row.

**R (source-verified):** [`n4m_scatter_sim_msc(a_low = -0.05, a_high = 0.05, b_low = 0.9, b_high = 1.1, seed = NULL, reference = c())`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L861).

```r
library(n4m)
spec <- n4m_scatter_sim_msc()
augmented <- n4m_augment(spec, X_train)
```

Use training spectra only.

**MATLAB / Octave (source-verified):** [`n4m.procedure(method_id, X, params, reference, Y, aux, outputFormat)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/procedure.m).

```matlab
addpath('bindings/matlab');
result = n4m.procedure('augmentation.scattering.scatter_sim_msc', X_train);
```

Use training spectra only.

**JavaScript / WASM (source-verified):** [`ScatterSimMSC.augment(X_train)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L2281).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const X_aug = new n4m.ScatterSimMSC().augment(X_train);
```

Use matrices with rows, cols and a row-major Float64Array named data. Use one sample per row.

**Rust (source-verified):** [`n4m::roles::run_procedure`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/rust/n4m/src/roles.rs).

```rust
use n4m::Context;
use n4m::roles::{FitInputs, run_procedure};

let ctx = Context::new()?;
let id = "augmentation.scattering.scatter_sim_msc";
let inputs = FitInputs::new(x);
let result = run_procedure(&ctx, id, None, &inputs)?;
let augmented = result.double_matrix("X")?;
```

Represent matrices with n4m::MatrixRef. x contains one sample per row.

## Explanations

### Bibliographic source

Geladi, MacDougall & Martens (1985), *Linearization and Scatter-Correction for Near-Infrared Reflectance Spectra of Meat*, Applied Spectroscopy 39, 491–500, DOI 10.1366/0003702854248656 (https://doi.org/10.1366/0003702854248656). The augmenter simulates the affine effects that MSC is designed to remove.

### Mathematical principle

Draw an offset and gain for each spectrum. The optional reference supplies the shape of the gain perturbation.

Draw $a$ and $b$ uniformly from their respective intervals. Without a reference return $a+bX$. With a reference spectrum $r$, return $X+a+(b-1)r$.

### Appropriate uses

Add global offsets and gains to test robustness to spectrally uniform scatter.

### Limits and validation

Use to simulate uniform scatter. To apply the gain change to a mean spectrum, supply the training mean as the reference vector.

### Implementation

The calculation is implemented in `cpp/src/core/augmentation/scattering/scatter_sim_msc.c`.

### Sources and provenance

https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/augmentation/scattering/scatter_sim_msc.h; https://doi.org/10.1366/0003702854248656

## Qualification

Comparison with [chemotools.augmentation.ScatterShift 0.0.0+c7a53094c3](https://github.com/paucablop/chemotools/blob/c7a53094c3b4ec789e3e4985c5bea95870426298/chemotools/augmentation/_scatter_shift.py).

The comparison uses a constant offset with bounds symmetric about zero and a gain with bounds symmetric about one. Both methods use the same draws.

`benchmarks/cross_binding/tests/test_published_spectral_augmentation.py:test_scatter_shift`


---

_See also_: [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)