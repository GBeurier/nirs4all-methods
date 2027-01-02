# `aug_local_mixup` — Nearest-neighbor constrained mixup

_Group_: **Augmentation** · _C ABI_: `n4m_augmentation_local_mixup_*`

## Description

Add synthetic spectra between similar specimens while preserving their numerical target relationships.

## Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `alpha` | `double` | `0.2` | Strictly positive shape parameter of the symmetric beta distribution. Small values favour mixtures close to either source. |
| `k_neighbors` | `int` | `5` | Number of nearest spectra eligible as interpolation donors for an observation. Minimum `1`. |
| `seed` | `int` (optional) | `0` | Seed that makes random draws reproducible. Minimum `0`. |
| `return_lineage` | `bool` | `false` | Retain the identity and mixing weights of source spectra alongside synthetic rows. |

A parameter that a call leaves unset (`None` in Python, `NULL` in R) takes the default of this table.

## API and bindings

**C ABI:** [`n4m_augmentation_local_mixup_apply`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/augmentation/mixup.h#L27) · [`n4m_augmentation_local_mixup_create`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/augmentation/mixup.h#L23) · [`n4m_augmentation_local_mixup_destroy`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/augmentation/mixup.h#L30). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`LocalMixup(*, alpha=0.2, k_neighbors=5, seed=None, return_lineage=False)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L1737).

```python
from n4m.roles import LocalMixup

X_aug, y_aug = LocalMixup().augment(X_train, y_train)
```

Use one sample per row. Put the corresponding measured responses in y_train.

**R (source-verified):** [`n4m_local_mixup(alpha = 0.2, k_neighbors = 5L, seed = NULL, return_lineage = FALSE)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L787).

```r
library(n4m)
spec <- n4m_local_mixup()
augmented <- n4m_augment(spec, X_train, y = y_train)
```

Use training spectra only. Match the response to the sample rows.

**MATLAB / Octave (source-verified):** [`n4m.procedure(method_id, X, params, reference, Y, aux, outputFormat)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/procedure.m).

```matlab
addpath('bindings/matlab');
result = n4m.procedure('augmentation.mixup.local_mixup', X_train, struct(), [], y_train);
```

Use training spectra only. Match the response to the sample rows.

**JavaScript / WASM (source-verified):** [`LocalMixup.augment(X_train, y_train)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L1740).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const { X: X_aug, Y: y_aug } = new n4m.LocalMixup().augment(X_train, y_train);
```

Use matrices with rows, cols and a row-major Float64Array named data. Use one sample per row. Put the corresponding measured responses in y_train.

**Rust (source-verified):** [`n4m::roles::run_procedure`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/rust/n4m/src/roles.rs).

```rust
use n4m::Context;
use n4m::roles::{FitInputs, run_procedure};

let ctx = Context::new()?;
let id = "augmentation.mixup.local_mixup";
let inputs = FitInputs::new(x).y(y);
let result = run_procedure(&ctx, id, None, &inputs)?;
let augmented = result.double_matrix("X")?;
```

Represent matrices with n4m::MatrixRef. x contains one sample per row. y holds the corresponding measured responses.

## Explanations

### Bibliographic source

Zhang et al. (2018). *mixup: Beyond Empirical Risk Minimization*. [Table 5](https://arxiv.org/pdf/1710.09412#page=9) compares random and nearest-neighbour pairing.

### Mathematical principle

Choose a neighbouring spectrum, then interpolate the two samples with a shared weight.

Compute exact Euclidean neighbors in X. For each row choose uniformly among its `k_neighbors` nearest non-self rows, draw $\lambda_i\sim\operatorname{Beta}(\alpha,\alpha)$, and form $X'_i=\lambda_iX_i+(1-\lambda_i)X_{n(i)}$. The query is excluded by row index, and equal distances are ordered by increasing row index. The same beta weight mixes the spectra and their targets.

### Appropriate uses

Add synthetic spectra between similar specimens while preserving their numerical target relationships.

### Limits and validation

Supply numeric targets y and at least k_neighbors + 1 rows (six by default). Missing spectral values are refused. Distances depend on the scales of the input columns.

### Implementation

The calculation is implemented in `cpp/src/core/augmentation/mixup/local_mixup.c`.

In the image classification experiment of Zhang et al. (2018) at weight decay $10^{-4}$, test error was 4.98% with neighbours and 4.24% with random pairs. Validate the choice on the spectra of interest.

### Sources and provenance

https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/augmentation/mixup/local_mixup.h; https://arxiv.org/abs/1710.09412


---

_See also_: [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)