# `transfer_metrics` — n4m.domain_adaptation.metrics.transfer_metrics

_Namespace_: **`n4m.domain_adaptation.metrics`** · _Fully-qualified_: `n4m.domain_adaptation.metrics.transfer_metrics` · _Catalog id_: `utilities.transfer_metrics`

## API surface

**C ABI:** [`n4m_domain_adaptation_transfer_metrics_compute`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/domain_adaptation.h#L85) · [`n4m_domain_adaptation_transfer_metrics_compute_v2`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/domain_adaptation.h#L111). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`TransferMetrics(*, n_components=10, k_neighbors=10, seed=None, paired=False, compute_trust=True)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L10518).

```python
from n4m.roles import TransferMetrics

result = TransferMetrics().run(X, X_target=X_target)
```

Use one sample per row. The default ten neighbours need more than 20 spectra in X and in X_target. Use X and X_target for the two populations with the same columns.

**R (source-verified):** [`n4m_transfer_metrics(n_components = 10L, k_neighbors = 10L, seed = NULL, paired = FALSE, compute_trust = TRUE)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L2287).

```r
library(n4m)
spec <- n4m_transfer_metrics()
result <- n4m_run(spec, X, X_target = X_target)
```

Use one row per sample and one column per feature. Supply target spectra on the same grid. The default ten neighbours need more than 20 spectra in X and in X_target.

**MATLAB / Octave (source-verified):** [`n4m.procedure(method_id, X, params, reference, Y, aux, outputFormat)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/procedure.m).

```matlab
addpath('bindings/matlab');
result = n4m.procedure('utilities.transfer_metrics', X, struct(), X_target);
```

Use one row per sample and one column per feature. Supply target spectra on the same grid. The default ten neighbours need more than 20 spectra in X and in X_target.

**JavaScript / WASM (source-verified):** [`TransferMetrics.run(X, undefined, { XTarget: X_target })`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L10765).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const result = new n4m.TransferMetrics().run(X, undefined, { XTarget: X_target });
```

Use matrices with rows, cols and a row-major Float64Array named data. Use one sample per row. The default ten neighbours need more than 20 spectra in X and in X_target. Use X and X_target for the two populations with the same columns.

**Rust (source-verified):** [`n4m::roles::run_procedure`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/rust/n4m/src/roles.rs).

```rust
use n4m::Context;
use n4m::roles::{FitInputs, run_procedure};

let ctx = Context::new()?;
let id = "utilities.transfer_metrics";
let inputs = FitInputs::new(x).x_target(x_target);
let result = run_procedure(&ctx, id, None, &inputs)?;
let cka_similarity = result.scalar("cka_similarity")?;
let centroid_distance = result.scalar("centroid_distance")?;
```

Represent matrices with n4m::MatrixRef. x contains one sample per row. Pair each row of x_target with the same sample in x.

### Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `n_components` | `int` | `10` | Number of retained latent dimensions used for representation comparison. Minimum `1`. |
| `k_neighbors` | `int` | `10` | Number of neighbours defining locality for neighbourhood preservation. Minimum `1`. |
| `seed` | `int` (optional) | `0` | Seed that makes random draws reproducible. Minimum `0`. |
| `paired` | `bool` | `false` | Indicate whether the two representations share observations in corresponding row order. |
| `compute_trust` | `bool` | `true` | Compute the neighbourhood rank statistic. False skips its neighbour bound and omits trustworthiness from the result. |

A parameter that a call leaves unset (`None` in Python, `NULL` in R) takes the default of this table.

## Explanations

### Bibliographic source

Kornblith, Norouzi, Lee & Hinton (2019), *Similarity of Neural Network Representations Revisited*, PMLR 97, 3519–3529 ([ICML proceedings](https://proceedings.mlr.press/v97/kornblith19a.html)). Venna & Kaski (2001), ICANN, LNCS 2130, 485–491 ([DOI](https://doi.org/10.1007/3-540-44668-0_68)); Lee & Verleysen (2009), *Quality assessment of dimensionality reduction: Rank-based criteria*, Neurocomputing 72(7–9), 1431–1443 ([DOI](https://doi.org/10.1016/j.neucom.2008.12.017)).

### Mathematical principle

Set `paired=true` only for the same specimens in matching order and equal row counts. For centred input matrices $X,Y$, linear CKA is $\|X^\top Y\|_F^2/(\|X^\top X\|_F\|Y^\top Y\|_F)$. Unpaired or constant inputs give NaN for CKA. Fit PCA separately to each set. Let $a,b$ be the retained component variances in descending order (sample divisor $n-1$ in each set). Define $c(a,b)=a^\top b/(\|a\|_2\|b\|_2)$. Then `rv_coefficient` is $c(a,b)$ and `covariance_similarity` is $c(a^2,b^2)$ with elementwise squares. A zero denominator gives NaN. Both can equal one for unrelated spectral directions or after multiplying one set by three. Use `grassmann_distance` to compare directions on a common feature axis. The RV here compares variance profiles. The Robert–Escoufier RV for paired rows uses the cross-products between the two tables.

### Appropriate uses

Comparing source and target representations around calibration transfer.

### Limits and validation

Trustworthiness and Procrustes disparity compare row i with row i up to the shorter row count, even with `paired=false` (default). Ignore both for unpaired data. Procrustes uses at most the first two components. Trustworthiness requires `1 <= k_neighbors < min(n_source, n_target) / 2`. Centroid and spread use a single PCA fitted on the stacked domains. A shared origin preserves mean shifts along the retained axes. Align features first. Unequal widths yield NaN for both distances. Spread subsampling depends on `seed`. Set `compute_trust=false` in the procedure to omit trustworthiness.

### Implementation

The two PCA fits use the same number of retained components for covariance comparison. Centroid and spread distances use a common PCA fitted to the stacked rows.

### Sources and provenance

https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/utilities/transfer_metrics.c

## Catalog note

Declare paired rows explicitly with `paired=true`. Equal row counts and corresponding sample order are required. Linear CKA compares the centered input representations, including representations of different feature widths. A constant representation or an unpaired domain yields NaN for CKA.
`covariance_similarity` is the n4m covariance-based comparison on separately fitted PCA score matrices and also accepts unpaired domains.
Trustworthiness uses the standard rank penalty and requires `1 <= k_neighbors < min(n_source, n_target) / 2`. For unequal domain sizes it compares the common-length row prefixes of the separately fitted PCA scores.
Centroid and spread use one PCA on the stacked observations, with a common mean and axes. Align features before calling. Both distances are NaN for unequal widths. Spread subsampling uses the native seed convention. The legacy C layout keeps its original covariance value in the historical field.
Set compute_trust=false in the generic procedure to omit the neighborhood calculation and result.


_See also_: [methods index](index.md).