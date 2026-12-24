# `aug_mixup` — Within-batch convex mixup of spectra

_Group_: **Augmentation** · _C ABI_: `n4m_augmentation_mixup_*`

## Description

Batch-wise mixup augmentation.

## Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `alpha` | `double` | `0.2` | Shape of the symmetric beta distribution. Small values favour mixtures close to one of the source observations. Minimum `0.0`. |
| `seed` | `int` (optional) | `0` | Seed that makes random draws reproducible. Minimum `0`. |
| `return_lineage` | `bool` | `false` | Retain the identity and mixing weights of source spectra alongside synthetic rows. |
| `per_batch` | `bool` | `false` | Share one mixing weight across all spectra in a batch. |

A parameter that a call leaves unset (`None` in Python, `NULL` in R) takes the default of this table.

## API and bindings

**C ABI (ABI 2):** [`n4m_augmentation_mixup_apply`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/augmentation/mixup.h#L16) · [`n4m_augmentation_mixup_create`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/augmentation/mixup.h#L13) · [`n4m_augmentation_mixup_destroy`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/augmentation/mixup.h#L19). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`Mixup(*, alpha=0.2, seed=None, return_lineage=False, per_batch=False)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L1732).

```python
from n4m.roles import Mixup

X_aug, y_aug = Mixup().augment(X_train, y_train)
```

Use one sample per row. Put the corresponding measured responses in y_train.

**R (source-verified):** [`n4m_mixup(alpha = 0.2, seed = NULL, return_lineage = FALSE, per_batch = FALSE)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L763).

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

**JavaScript / WASM (source-verified):** [`Mixup.augment(X_train, y_train)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L1754).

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

A random permutation pairs rows. The role applies the same convex interpolation to spectra and targets. By default, an independent Beta(alpha, alpha) weight is sampled per row. Set per_batch to share a single weight across the minibatch, as the paper's training code does.

### Appropriate uses

Regularizing models by filling linear neighborhoods between observed spectra.

### Limits and validation

Pairing is restricted to the batch. The published Keras profile uses numeric targets that can be interpolated and compares the per-row weights on float64 input.

### Implementation

Use the generic Mixup augmenter to return mixed targets and optionally lineage. The dedicated ABI-2 augmenter retains its per-row draw profile.

The ABI-2 implementation is the `n4m_augmentation_mixup_*` lifecycle in libn4m.

### Sources and provenance

https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/augmentation/mixup/mixup.h; https://arxiv.org/abs/1710.09412

## Qualification

Primary reference: Keras MixUp 3.13.2.
Dense float64 features and numeric regression targets with per_batch=false. Replay the recorded partner permutation and the per-row beta weights.

Two cells, exact transformed features, targets, weights and partner indices.
`benchmarks/cross_binding/tests/test_stochastic_augmentation_references.py:test_mixup_published_draws`


---

_See also_: [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)