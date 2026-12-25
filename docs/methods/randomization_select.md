# `randomization_select` — Randomisation test (Y-permutation)

_Group_: **Variable selector** · _Registry tolerance_: `0.0`
 · _Parity reference_: **published reference, recorded draws** (scipy.stats.monte_carlo_test + sklearn.cross_decomposition.PLSRegression)

## Description

Randomization-test selector

### Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `n_components` | `int` | `2` | Number of latent components extracted (k). Minimum `1`. |
| `n_permutations` | `int` | `200` | Number of Y-permutations used to build the null distribution. Minimum `1`. |
| `randomization_seed` | `int` (optional) | `0` | Seed for the permutation generator. Minimum `0`. |
| `alpha` | `double` | `0.05` | Significance level for the permutation-based variable retention test. Minimum `0.0`. Maximum `1.0`. |

A parameter that a call leaves unset (`None` in Python, `NULL` in R) takes the default of this table.

## Explanations

### Bibliographic source

Phipson, B. & Smyth, G. K. (2010). *Permutation p-values should never be zero: calculating exact p-values when permutations are randomly drawn*. Statistical Applications in Genetics and Molecular Biology 9(1), article 39. Verified primary link: [https://doi.org/10.2202/1544-6115.1585](https://doi.org/10.2202/1544-6115.1585). Westad, F. & Martens, H. (2000), JNIRS 8(2), 117–124 ([https://doi.org/10.1255/jnirs.271](https://doi.org/10.1255/jnirs.271)), formerly cited here, describes a different method: jack-knife significance tests of PLS coefficients in cross-validation (R pls `jack.test`).

### Mathematical principle

The PLS model is fitted on the observed responses, and the score of each variable is the largest absolute regression coefficient over the responses. The responses are permuted `n_permutations` times (B) and the model refitted each time; with c the number of permutations whose score reaches the observed one, the p-value is (c + 1) / (B + 1), and the variables with p <= alpha are retained.

### Appropriate uses

Permutation testing of individual wavelength association under a specified exchangeability null.

### Limits and validation

Current selection uses p <= alpha without multiplicity correction; Benjamini--Hochberg is only a recommendation, not implemented.

### Implementation

The native selector uses a continuous seeded SplitMix64 stream. The null calibration checks a coarse Kolmogorov–Smirnov bound across independent null datasets. No published implementation of this per-variable PLS coefficient permutation selector was identified. The unadjusted cutoff is p <= alpha.

### Sources and provenance

Current implementation: [cpp/src/core/randomization_selection.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/randomization_selection.cpp).

## Qualification

The primary reference uses scipy.stats.monte_carlo_test + sklearn.cross_decomposition.PLSRegression (composed stock primitives).
One component, one response. Per-feature Monte Carlo tails on 19 shared seeded permutations. Compare selected support at alpha 0.1.


### API and bindings

**C ABI (ABI 2):** [`n4m_feature_selection_randomization_select`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/feature_selection.h#L424). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`Randomization(*, n_components=2, n_permutations=200, randomization_seed=None, alpha=0.05)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L8106).

```python
from n4m.roles import Randomization

model = Randomization()
model.fit(X_train, y_train)
selected = model.transform(X_new)
```

Use one sample per row. Put the corresponding measured responses in y_train. Keep the same columns for new samples in X_new.

**R (source-verified):** [`n4m_randomization(n_components = 2L, n_permutations = 200L, randomization_seed = NULL, alpha = 0.05)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L1975).

```r
library(n4m)
spec <- n4m_randomization()
fit <- n4m_estimator_fit(spec, X_train, y = y_train)
transformed <- n4m_estimator_transform(fit, X_new)
```

Use training and new spectra with the same columns in the same order. Match the response to the sample rows.

**MATLAB / Octave (source-verified):** [`n4m.RolePipeline(steps, featureNames, options)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/RolePipeline.m).

```matlab
addpath('bindings/matlab');
step = struct('method_id', 'selection.randomization');
model = n4m.RolePipeline({step});
model.fit(X_train, y_train);
transformed = model.transform(X_new);
model.close();
```

Use training and new spectra with the same columns in the same order. Match the response to the sample rows.

**JavaScript / WASM (source-verified):** [`Randomization.fit(X_train, y_train)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L8802).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const model = new n4m.Randomization();
let selected;
try {
  model.fit(X_train, y_train);
  selected = model.transform(X_new);
} finally {
  model.dispose();
}
```

Use matrices with rows, cols and a row-major Float64Array named data. Use one sample per row. Put the corresponding measured responses in y_train. Keep the same columns for new samples in X_new.

**Rust (source-verified):** [`n4m::roles::Estimator::new`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/rust/n4m/src/roles.rs).

```rust
use n4m::Context;
use n4m::roles::{Estimator, FitInputs};

let ctx = Context::new()?;
let id = "selection.randomization";
let inputs = FitInputs::new(x).y(y);
let mut model = Estimator::new(&ctx, id, None)?;
model.fit(&ctx, &inputs)?;
let selected = model.selected_indices()?;
let transformed = model.transform(&ctx, x_new)?;
```

Represent matrices with n4m::MatrixRef. x contains one sample per row. y holds the corresponding measured responses. Keep the same column order for new samples in x_new.

**Registry parity references** 📐

:::{card}
:class-card: external-refs

- 📐 **Primary** — scipy.stats.monte_carlo_test + sklearn.cross_decomposition.PLSRegression (Python, composed-primitives): Composed stock primitives. scipy.stats.monte_carlo_test + sklearn.cross_decomposition.PLSRegression.. Native output compared with the recorded reference draws injected.

- **Parity evidence** — Exact set equality. `benchmarks/cross_binding/tests/test_preset_outputs.py:test_randomization_campaign_reference`; protocol in [selector published references](../parity/selector_published_references.md). Timings and the per-case comparison are in the anchored campaign.

:::

### Benchmarks

_This source page has no benchmark results. Qualified documentation builds add the recorded scenarios here._

---

_See also_: [benchmark overview](../benchmarks/overview.md) · [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)