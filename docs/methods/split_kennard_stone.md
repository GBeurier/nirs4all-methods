# `split_kennard_stone` — Kennard–Stone maximin calibration split

_Group_: **Splitters** · _C ABI_: `n4m_model_selection_kennard_stone_*`

## Description

Kennard-Stone train/test split.

## Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `test_size` | `double` (optional) | `0.25` | Fraction of observations assigned to the test set when the training count is unspecified. Minimum `0.0`. Maximum `1.0`. |
| `n_train` | `int` (optional) | `0` | Explicit number of calibration rows. Supply this or an explicit test fraction. The default test fraction is 0.25. Minimum `0`. |
| `metric` | `enum` | `"euclidean"` | Choose Euclidean, Manhattan, cosine, correlation (one minus Pearson correlation), Chebyshev (largest absolute difference) or Mahalanobis. For Mahalanobis use Euclidean distance on PC scores divided by their sample standard deviations, as in [prospectr](https://rdrr.io/cran/prospectr/man/kenStone.html). For $n$ rows and $p$ columns, discard eigenvalues at or below machine precision times $\max(n,p)$ times the largest eigenvalue. This uses a pseudoinverse for singular data. With $n-1$ components, as when $p \ge n$, all rows are equally distant, so the method asks for a smaller `pca_components`. Correlation is refused on PC scores, where it would depend on their arbitrary signs. Values are `euclidean`, `manhattan`, `cosine`, `correlation`, `chebyshev`, `mahalanobis`. |
| `pca_components` | `double` | `0` | Zero uses all dimensions. A positive integer fixes the centered PCA dimension. A fraction strictly between zero and one keeps the shortest prefix reaching that share of total variance. Minimum `0`. |

A parameter that a call leaves unset (`None` in Python, `NULL` in R) takes the default of this table.

## API and bindings

**C ABI:** [`n4m_model_selection_kennard_stone_create`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/model_selection.h#L77) · [`n4m_model_selection_kennard_stone_destroy`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/model_selection.h#L79) · [`n4m_model_selection_kennard_stone_split`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/model_selection.h#L80). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`KennardStone(*, test_size=None, n_train=None, metric='euclidean', pca_components=0)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L10123).

```python
from n4m.roles import KennardStone

folds = list(KennardStone().split(X))
```

Use one sample per row.

**R (source-verified):** [`n4m_kennard_stone(test_size = NULL, n_train = NULL, metric = "euclidean", pca_components = 0.0)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L2217).

```r
library(n4m)
spec <- n4m_kennard_stone(test_size = 0.25)
folds <- n4m_split(spec, X)
```

Use one row per sample and one column per feature.

**MATLAB / Octave (source-verified):** [`n4m.procedure(method_id, X, params, reference, Y, aux, outputFormat)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/procedure.m).

```matlab
addpath('bindings/matlab');
params = struct('test_size', 0.25);
result = n4m.procedure('splitters.kennard_stone', X, params);
folds = result.folds;  % Add 1 to train and test indices before indexing X.
```

Use one row per sample and one column per feature.

**JavaScript / WASM (source-verified):** [`KennardStone.split(X)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L10325).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const folds = new n4m.KennardStone().split(X);
```

Use matrices with rows, cols and a row-major Float64Array named data. Use one sample per row.

**Rust (source-verified):** [`n4m::roles::run_procedure`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/rust/n4m/src/roles.rs).

```rust
use n4m::Context;
use n4m::roles::{FitInputs, run_procedure};

let ctx = Context::new()?;
let id = "splitters.kennard_stone";
let inputs = FitInputs::new(x);
let result = run_procedure(&ctx, id, None, &inputs)?;
let folds = result.folds()?;
```

Represent matrices with n4m::MatrixRef. x contains one sample per row.

## Explanations

### Bibliographic source

Kennard & Stone (1969), *Computer Aided Design of Experiments*, Technometrics 11(1), 137–148, DOI 10.1080/00401706.1969.10490666 (https://doi.org/10.1080/00401706.1969.10490666). The secondary reference is described in Burns, Spiekermann, Bhattacharjee, Vlachos & Green (2023), *Machine Learning Validation via Rational Dataset Sampling with astartes*, Journal of Open Source Software 8(91), 5996, https://doi.org/10.21105/joss.05996.

### Mathematical principle

Compute pairwise distances in X, initialize the training set with the globally farthest pair, then repeatedly add the unselected sample maximizing its minimum distance to the selected set. For n samples, `test_size` gives $n_{test}=\lceil n\,test\_size\rceil$ and the remaining maximin points are training.

### Appropriate uses

Constructing a calibration set that covers X-space while reserving the complement for testing.

### Limits and validation

Distances are Euclidean on the original columns by default. Use `metric` to change the distance or `pca_components` to project X first. The remaining test rows may underrepresent extreme spectra. In Python, `split(X, y, groups)` ignores `y` and `groups`, as in scikit-learn. Specify either n_train or test_size, never both.

### Implementation

Python role API `n4m.model_selection.splitters.KennardStone`; binding class `KennardStoneSplitter`; ABI 2 family `n4m_model_selection_kennard_stone_{create,split,destroy}`. Primary reference: R `prospectr::kenStone` (prospectr 0.2.8, A. Stevens and L. Ramirez-Lopez) with Euclidean distance on raw columns and a canonicalised initial pair (`bindings/python/tests/test_catalog_splitter_references.py::test_kennard_stone_against_prospectr`). Secondary reference: Python `astartes` 1.3.3 `train_test_split(sampler='kennard_stone')`, `equivalent`: identical training rows in identical selection order and identical test sets on four shapes from 24x24 to 20x220 (`benchmarks/cross_binding/tests/test_published_references_splitters.py::test_kennard_stone_matches_astartes`).

The ABI-2 implementation is the `n4m_model_selection_kennard_stone_*` lifecycle in libn4m.

### Sources and provenance

https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/splitters/kennard_stone.h; https://doi.org/10.1080/00401706.1969.10490666; https://doi.org/10.21105/joss.05996; https://CRAN.R-project.org/package=prospectr


---

_See also_: [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)