# `transfer_choice` — n4m.domain_adaptation.metrics.transfer_choice

_Namespace_: **`n4m.domain_adaptation.metrics`** · _Fully-qualified_: `n4m.domain_adaptation.metrics.transfer_choice` · _Catalog id_: `utilities.transfer_choice`

## API surface

**C ABI:** [`n4m_transfer_choice_options_init_v1`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/domain_adaptation.h#L169) · [`n4m_transfer_choice_create_v1`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/domain_adaptation.h#L177) · [`n4m_transfer_choice_destroy`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/domain_adaptation.h#L181) · [`n4m_transfer_choice_next_v1`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/domain_adaptation.h#L186) · [`n4m_transfer_choice_submit_v1`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/domain_adaptation.h#L194) · [`n4m_transfer_choice_leave_out_v1`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/domain_adaptation.h#L199) · [`n4m_transfer_choice_result_v1`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/domain_adaptation.h#L208) · [`n4m_transfer_choice_default_candidates_v1`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/domain_adaptation.h#L215). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`TransferChoice(*, n_components=10, depth=1, keep=5, centroid_weight=0.4, covariance_weight=0.3, spread_weight=0.2, evr_weight=0.1, seed=None)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L10641).

```python
from n4m.roles import TransferChoice

result = TransferChoice().run(X, X_target=X_target)
```

Use one sample per row. Use X and X_target for the two populations with the same columns.

**R (source-verified):** [`n4m_transfer_choice(n_components = 10L, depth = 1L, keep = 5L, centroid_weight = 0.4, covariance_weight = 0.3, spread_weight = 0.2, evr_weight = 0.1, seed = NULL)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L2313).

```r
library(n4m)
spec <- n4m_transfer_choice()
result <- n4m_run(spec, X, X_target = X_target)
```

Use one row per sample and one column per feature. Supply target spectra on the same grid.

**MATLAB / Octave (source-verified):** [`n4m.procedure(method_id, X, params, reference, Y, aux, outputFormat)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/procedure.m).

```matlab
addpath('bindings/matlab');
result = n4m.procedure('utilities.transfer_choice', X, struct(), X_target);
```

Use one row per sample and one column per feature. Supply target spectra on the same grid.

**JavaScript / WASM (source-verified):** [`TransferChoice.run(X, undefined, { XTarget: X_target })`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L10867).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const result = new n4m.TransferChoice().run(X, undefined, { XTarget: X_target });
```

Use matrices with rows, cols and a row-major Float64Array named data. Use one sample per row. Use X and X_target for the two populations with the same columns.

**Rust (source-verified):** [`n4m::roles::run_procedure`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/rust/n4m/src/roles.rs).

```rust
use n4m::Context;
use n4m::roles::{FitInputs, run_procedure};

let ctx = Context::new()?;
let id = "utilities.transfer_choice";
let inputs = FitInputs::new(x).x_target(x_target);
let result = run_procedure(&ctx, id, None, &inputs)?;
let scores = result.double_matrix("scores")?;
```

Represent matrices with n4m::MatrixRef. x contains one sample per row. Supply the second matrix as x_target.

### Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `n_components` | `int` | `10` | Number of principal components of the measures. Minimum `1`. |
| `depth` | `int` | `1` | Largest number of candidates in a chain. Minimum `1`. |
| `keep` | `int` | `5` | Number of candidates, from the best, that make the longer chains. Minimum `1`. |
| `centroid_weight` | `double` | `0.4` | Weight of the part of the centroid distance that the steps remove. |
| `covariance_weight` | `double` | `0.3` | Weight of the covariance similarity. |
| `spread_weight` | `double` | `0.2` | Weight of the part of the spread distance that the steps remove. |
| `evr_weight` | `double` | `0.1` | Weight of the explained variance ratio that the steps keep. |
| `seed` | `int` (optional) | `0` | Seed of the subsample of the spread distance. It has an effect above 100 spectra in one set. Minimum `0`. |

A parameter that a call leaves unset (`None` in Python, `NULL` in R) takes the default of this table.

## Explanations

### Bibliographic source

The score is a rule of n4m. For the practice of calibration transfer: Workman, J. J. (2018). A Review of Calibration Transfer Practices and Instrument Differences in Spectroscopy. Applied Spectroscopy 72(3), 340-365. [DOI](https://doi.org/10.1177/0003702817736064).

### Mathematical principle

Apply each candidate to the spectra of both instruments and score how much closer it brings them. Then join the best candidates in longer chains. For centroid distance $d$, spread distance $s$, covariance similarity $C$ and source explained variance ratio $e$, the default score is $0.4r(d)+0.3C+0.2r(s)+0.1h(e)$. Subscript 0 denotes the unprocessed data. Use $r(x)=1-x/x_0$ clipped to $[-1,1]$ and $h(e)=\min(1,e/e_0)$. For $x_0<10^{-10}$ use $r(x)=-\min(x,1)$. For $e_0<10^{-10}$ use 1 if $e$ is also below that threshold and 0 otherwise. A nonfinite $C$ counts as zero. The other three inputs must be finite.

### Appropriate uses

Spectra of a second instrument without samples measured on both.

### Limits and validation

Covariance similarity ignores spectral directions and overall scale. Smoothing or a second derivative can concentrate variance in a few components while removing information about the target. Check the highest scoring chains on samples with measured reference values.

### Implementation

The reference applies the candidates with NumPy, SciPy and PyWavelets, measures the two sets and searches the chains. It imports no n4m code.

### Sources and provenance

https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/utilities/transfer_choice.cpp; https://github.com/GBeurier/nirs4all-methods/blob/main/parity/transfer_choice_reference.py

## Qualification

The primary reference uses numpy.linalg.svd, scipy.signal, scipy.ndimage and pywt.dwt (composed stock primitives).
The 18 default candidates, the four measures of the score, the score and the search of chains, with at most 100 spectra in each set.

## Catalog note

Rank the preprocessing chains that bring the spectra of a second instrument close to those of the first one. The score is a rule of n4m, not a published one.
Four measures make the score: centroid_distance, covariance_similarity, spread_distance and evr_source. cka_similarity, grassmann_distance, rv_coefficient, procrustes_disparity and evr_target are reported and have no part in it.
The procedure compares 18 default candidates. The session n4m_transfer_choice_* of the C ABI runs the same search on the candidates of the caller.


_See also_: [methods index](index.md).