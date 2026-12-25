# `spectral_encoding` — n4m.decomposition.spectral_encoding

_Namespace_: **`n4m.decomposition`** · _Fully-qualified_: `n4m.decomposition.spectral_encoding` · _Catalog id_: `preprocessing.feature_selection.spectral_encoding`

## API surface

**C ABI (ABI 2):** [`n4m_decomposition_spectral_create`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/decomposition.h#L19) · [`n4m_decomposition_spectral_destroy`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/decomposition.h#L23) · [`n4m_decomposition_spectral_fit`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/decomposition.h#L24) · [`n4m_decomposition_spectral_output_cols`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/decomposition.h#L26) · [`n4m_decomposition_spectral_transform`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/decomposition.h#L28) · [`n4m_decomposition_spectral_export_affine`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/decomposition.h#L32). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`SpectralEncoding(*, kind='lvse', width=64, rank=4, overlap=0, standardize=True, snv=False, max_iter=60, tol=0.001)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L6051).

```python
from n4m.roles import SpectralEncoding

model = SpectralEncoding()
model.fit(X_train)
transformed = model.transform(X_new)
```

Use one sample per row. Keep the same columns for new samples in X_new.

**R (source-verified):** [`n4m_spectral_encoding(kind = "lvse", width = 64L, rank = 4L, overlap = 0.0, standardize = TRUE, snv = FALSE, max_iter = 60L, tol = 0.001)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L1603).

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

**JavaScript / WASM (source-verified):** [`SpectralEncoding.fit(X_train)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L6601).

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
| `width` | `int` | `64` | Nominal number of wavelengths in each local window. Minimum `1`. |
| `rank` | `int` | `4` | Number of latent scores or factors retained by the chosen representation. Minimum `1`. |
| `overlap` | `double` | `0.0` | Overlap between adjacent windows used to build the local features. Minimum `0.0`. Maximum `1.0`. |
| `standardize` | `bool` | `true` | Scale wavelength columns by their calibration standard deviations before local encoding. |
| `snv` | `bool` | `false` | Apply rowwise scatter normalization before extracting local features. |
| `max_iter` | `int` | `60` | Maximum iterations for iterative solvers. Minimum `1`. |
| `tol` | `double` | `0.001` | Relative projected-gradient violation used to stop GCU coordinate descent. Local SVD uses its own decomposition. Minimum `0.0`. Maximum `1.0`. |

## Explanations

### Bibliographic source

No single canonical paper specifies this combined n4m lifecycle. The exact local subspace and global nonnegative constructions are defined by the current C++ implementation and its spectral-encoding contract.

### Mathematical principle

LVSE centers and optionally scales each channel on training rows, then uses exact local Gram SVD bases over fixed or overlapping windows; small singular modes are zeroed and the retained coordinates form a fitted spectral representation. GCU subtracts training channel minima, applies a global scale and fits nonnegative factors with NNDSVDa initialization and cyclic coordinate descent. Query rows reuse the fitted bases and scaling instead of refitting them.

### Appropriate uses

Representing NIR spectra by local subspaces or global nonnegative factors before a downstream estimator, with encoder window, rank and overlap chosen inside training-fold validation.

### Limits and validation

Fitting an encoder before the data split leaks validation spectra. Overlapping LVSE windows do not generally form one orthogonal projector; SNV-enabled LVSE and GCU are non-affine in raw inputs. Exact SVD on all supplied rows does not promise bitwise parity with stochastic or subsampled research prototypes.

### Implementation

The `n4m_decomposition_spectral_*` C ABI owns the fitted lifecycle. `cpp/src/core/spectral_encoding.cpp` implements the numerical transforms; Python, R, MATLAB and WASM bindings marshal data to that same native engine.

### Sources and provenance

https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/spectral_encoding.cpp; https://github.com/GBeurier/nirs4all-methods/blob/main/docs/methods/spectral_encoding.md

## Qualification

The primary reference uses NumPy SVD + sklearn.decomposition.NMF (composed stock primitives).
Window SVD or rank-one nonnegative coding. The additional SDK control compares window scores up to column signs.

The rank-one standardized LVSE sample Gram matrix is preserved. The GCU rank-one scores preserve the nonnegative training ratios.
The complete analytic invariant of the fixture.

Compare to the stated analytic result within the tolerance asserted by the witness.
`bindings/python/tests/test_s17a_analytic_witnesses.py:test_spectral_encoding_full_rank_lvse_preserves_the_standardized_gram`

## Catalog note

Shared lifecycle for LVSE (kind 0) and GCU (kind 1). Python exposes LVSE and GCU; R exposes lvse_fit and gcu_fit; WASM exposes SpectralEncoder. The transformer role (ABI 2.28) fits the same encoder: kind lvse or gcu, max_iter and tol are the GCU iterations and tolerance, and overlap must stay below 1. Exact SVD, no implicit subsampling. See docs/methods/spectral_encoding.md.


_See also_: [methods index](index.md).