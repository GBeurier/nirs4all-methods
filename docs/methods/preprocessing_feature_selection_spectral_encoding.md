# `spectral_encoding` — n4m.decomposition.spectral_encoding

_Namespace_: **`n4m.decomposition`** · _Fully-qualified_: `n4m.decomposition.spectral_encoding` · _Catalog id_: `preprocessing.feature_selection.spectral_encoding`

## API surface

**C ABI:** [`n4m_decomposition_spectral_create`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/decomposition.h#L19) · [`n4m_decomposition_spectral_destroy`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/decomposition.h#L23) · [`n4m_decomposition_spectral_fit`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/decomposition.h#L24) · [`n4m_decomposition_spectral_output_cols`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/decomposition.h#L26) · [`n4m_decomposition_spectral_transform`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/decomposition.h#L28) · [`n4m_decomposition_spectral_export_affine`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/decomposition.h#L32). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`SpectralEncoding(*, kind='lvse', width=64, rank=4, overlap=0, standardize=True, snv=False, max_iter=60, tol=0.001)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L6650).

```python
from n4m.roles import SpectralEncoding

model = SpectralEncoding()
model.fit(X_train)
transformed = model.transform(X_new)

# Standalone encoders and affine export
from n4m.decomposition import LVSE, GCU

local = LVSE(width=32, rank=2, overlap=0.5).fit(X_train)
Z_new = local.transform(X_new)
A, offset = local.export_linear_operator()
# Z_new == X_new @ A.T + offset

global_factors = GCU(rank=16, max_iter=60).fit(X_train)
H_new = global_factors.transform(X_new)
```

Use one sample per row. Keep the same columns for new samples in X_new.

**R (source-verified):** [`n4m_spectral_encoding(kind = "lvse", width = 64L, rank = 4L, overlap = 0.0, standardize = TRUE, snv = FALSE, max_iter = 60L, tol = 0.001)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L1707).

```r
library(n4m)
spec <- n4m_spectral_encoding()
fit <- n4m_estimator_fit(spec, X_train)
transformed <- n4m_estimator_transform(fit, X_new)
```

Use training and new spectra with the same columns in the same order.

**MATLAB / Octave (source-verified):** [`n4m.RolePipeline(steps, featureNames, options)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/RolePipeline.m).

```matlab
addpath('bindings/matlab');
step = struct('method_id', 'preprocessing.feature_selection.spectral_encoding');
model = n4m.RolePipeline({step});
model.fit(X_train, []);
transformed = model.transform(X_new);
model.close();
```

Use training and new spectra with the same columns in the same order.

**JavaScript / WASM (source-verified):** [`SpectralEncoding.fit(X_train)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L7122).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const model = new n4m.SpectralEncoding();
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
let id = "preprocessing.feature_selection.spectral_encoding";
let inputs = FitInputs::new(x);
let mut model = Estimator::new(&ctx, id, None)?;
model.fit(&ctx, &inputs)?;
let transformed = model.transform(&ctx, x_new)?;
```

Represent matrices with n4m::MatrixRef. x contains one sample per row. Keep the same column order for new samples in x_new.

**Python function:** [`LVSE(width=64, rank=4, overlap=0.0, standardize=True, snv=False)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/_spectral_encoding.py#L90). Import it with `from n4m.decomposition import LVSE`. It has the parameters of this signature and not those of the table.

### Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `kind` | `enum` | `"lvse"` | Choose local SVD features (LVSE) or global nonnegative matrix factorization (GCU). Values are `lvse`, `gcu`. |
| `width` | `int` | `64` | LVSE window size in channels. Use at least 2. GCU uses the full spectrum. |
| `rank` | `int` | `4` | Capped at `min(training rows, window width) - 1` for LVSE and `min(training rows, channels) - 1` for GCU. Minimum `1`. |
| `overlap` | `double` | `0.0` | Fraction shared by adjacent LVSE windows, from 0 inclusive to 1 exclusive. |
| `standardize` | `bool` | `true` | Scale wavelength columns by their calibration standard deviations before local encoding. |
| `snv` | `bool` | `false` | Apply row SNV before channel scaling. Only `kind=lvse` accepts this option. |
| `max_iter` | `int` | `60` | Maximum iterations for iterative solvers. Minimum `1`. |
| `tol` | `double` | `0.001` | Relative projected-gradient violation used to stop GCU coordinate descent. Local SVD uses its own decomposition. Minimum `0.0`. Maximum `1.0`. |

## Explanations

### Bibliographic source

LVSE uses local singular value decomposition. GCU uses nonnegative matrix factorization with NNDSVDa initialization. The scaling and window rules are implementation-specific.

### Mathematical principle

LVSE centres each channel and by default divides by its training population standard deviation. It projects windows onto local singular vectors. GCU subtracts the training channel minima and divides by the population standard deviation of all training values. It clips negative values to zero and fits nonnegative factors by coordinate descent. Both methods floor their scale at 1e-8 and reuse the fitted basis on new spectra.

### Appropriate uses

Representing NIR spectra by local subspaces or global nonnegative factors before a downstream estimator, with encoder window, rank and overlap chosen inside training-fold validation.

### Limits and validation

Use at least two rows and two channels. Fit within each training fold. LVSE skips one-channel tails and returns zero scores for singular values at or below $4\sqrt{\epsilon}$ times the largest in the window, where $\epsilon$ is machine precision. Only LVSE without row SNV supports affine export.

### Implementation

Fit uses all supplied rows. The affine LVSE export includes channel scaling and the learned offset.

### Sources and provenance

https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/spectral_encoding.cpp

## Qualification

Comparison with NumPy SVD + sklearn.decomposition.NMF.

The comparison covered local SVD scores and rank-one nonnegative coding. Singular vectors may have opposite signs for the same subspace.


_See also_: [methods index](index.md).