# `aug_mixup` — Within-batch convex mixup of spectra

_Group_: **Augmentation** · _C ABI_: `n4m_augmentation_mixup_*`

## Description

Regularize a calibration by interpolating between pairs of spectra and their numerical responses.

## Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `alpha` | `double` | `0.2` | Strictly positive shape parameter of the symmetric beta distribution. Small values favour mixtures close to either source. |
| `seed` | `int` (optional) | `0` | Seed that makes random draws reproducible. Minimum `0`. |
| `return_lineage` | `bool` | `false` | Retain the identity and mixing weights of source spectra alongside synthetic rows. |
| `per_batch` | `bool` | `false` | Share one mixing weight across all spectra in a batch. |

A parameter that a call leaves unset (`None` in Python, `NULL` in R) takes the default of this table.

## API and bindings

**C ABI:** [`n4m_augmentation_mixup_apply`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/augmentation/mixup.h#L16) · [`n4m_augmentation_mixup_create`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/augmentation/mixup.h#L13) · [`n4m_augmentation_mixup_destroy`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/augmentation/mixup.h#L19). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`Mixup(*, alpha=0.2, seed=None, return_lineage=False, per_batch=False)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L1762).

```python
from n4m.roles import Mixup

X_aug, y_aug = Mixup().augment(X_train, y_train)
```

Use one sample per row. Put the corresponding measured responses in y_train.

**R (source-verified):** [`n4m_mixup(alpha = 0.2, seed = NULL, return_lineage = FALSE, per_batch = FALSE)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L791).

```r
library(n4m)
spec <- n4m_mixup()
augmented <- n4m_augment(spec, X_train, y = y_train)
```

Use training spectra only. Match the response to the sample rows.

**MATLAB / Octave (source-verified):** [`n4m.procedure(method_id, X, params, reference, Y, aux, outputFormat)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/procedure.m).

```matlab
addpath('bindings/matlab');
result = n4m.procedure('augmentation.mixup.mixup', X_train, struct(), [], y_train);
```

Use training spectra only. Match the response to the sample rows.

**JavaScript / WASM (source-verified):** [`Mixup.augment(X_train, y_train)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L1773).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const { X: X_aug, Y: y_aug } = new n4m.Mixup().augment(X_train, y_train);
```

Use matrices with rows, cols and a row-major Float64Array named data. Use one sample per row. Put the corresponding measured responses in y_train.

**Rust (source-verified):** [`n4m::roles::run_procedure`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/rust/n4m/src/roles.rs).

```rust
use n4m::Context;
use n4m::roles::{FitInputs, run_procedure};

let ctx = Context::new()?;
let id = "augmentation.mixup.mixup";
let inputs = FitInputs::new(x).y(y);
let result = run_procedure(&ctx, id, None, &inputs)?;
let augmented = result.double_matrix("X")?;
```

Represent matrices with n4m::MatrixRef. x contains one sample per row. y holds the corresponding measured responses.

## Explanations

### Bibliographic source

Zhang, Cisse, Dauphin & Lopez-Paz (2018), *mixup: Beyond Empirical Risk Minimization*, ICLR, arXiv:1710.09412 (https://arxiv.org/abs/1710.09412).

### Mathematical principle

A random permutation pairs rows. Apply the same convex interpolation to spectra and targets. By default, an independent Beta(alpha, alpha) weight is sampled per row. Set per_batch to share a single weight across the minibatch, as the paper's training code does.

For spectra $x_i,x_j$ and paired targets $y_i,y_j$, use the same beta-distributed weight $u$ to produce $(ux_i+(1-u)x_j,uy_i+(1-u)y_j)$.

### Appropriate uses

Regularize a calibration by interpolating between pairs of spectra and their numerical responses.

### Limits and validation

Supply numeric targets y that can be interpolated. Pairing is restricted to the batch. A missing value can propagate to a second row.

The published Keras profile compares the per-row weights on float64 inputs with interpolable targets.

### Implementation

The calculation is implemented in `cpp/src/core/augmentation/mixup/mixup.c`.

### Sources and provenance

https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/augmentation/mixup/mixup.h; https://arxiv.org/abs/1710.09412

## Qualification

Comparison with [Keras MixUp 3.13.2](https://keras.io/api/layers/preprocessing_layers/image_augmentation/mix_up/).

The comparison uses numeric regression targets and double-precision features. It reuses the partner permutation and the beta weight drawn for each row.

`benchmarks/cross_binding/tests/test_stochastic_augmentation_references.py:test_mixup_published_draws`


---

_See also_: [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)