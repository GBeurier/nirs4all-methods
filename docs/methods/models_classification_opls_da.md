# `opls_da` — n4m.estimators.classification.opls_da

_Namespace_: **`n4m.estimators.classification`** · _Fully-qualified_: `n4m.estimators.classification.opls_da` · _Catalog id_: `models.classification.opls_da`

## API surface

**C ABI:** no standalone exported symbol is declared for this method.

**Python (source-verified):** [`OPLSDA(*, n_components=2, pls_components=1, scale_x=True, scale_y=True, probability='softmax')`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L4068).

```python
from n4m.roles import OPLSDA

import numpy as np

class_ids = np.asarray(y_train).ravel()  # One integer class code per sample.
model = OPLSDA()
model.fit(X_train, class_ids)
classes = model.predict(X_new)
```

Use one sample per row. Give each calibration spectrum an integer class code. Keep the same columns for new samples in X_new.

**R (source-verified):** [`n4m_opls_da(n_components = 2L, pls_components = 1L, scale_x = TRUE, scale_y = TRUE, probability = "softmax")`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L1231).

```r
library(n4m)
spec <- n4m_opls_da()
fit <- n4m_estimator_fit(spec, X_train, y = labels)
predictions <- predict(fit, X_new)
```

Use training and new spectra with the same columns in the same order. Provide integer labels for each sample.

**MATLAB / Octave (source-verified):** [`n4m.RolePipeline(steps, featureNames, options)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/RolePipeline.m).

```matlab
addpath('bindings/matlab');
step = struct('method_id', 'models.classification.opls_da');
model = n4m.RolePipeline({step});
model.fit(X_train, [], struct('labels', labels));
predictions = model.predict(X_new);
model.close();
```

Use training and new spectra with the same columns in the same order. Provide integer labels for each sample.

**JavaScript / WASM (source-verified):** [`OPLSDA.fit(X_train, class_ids)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L4294).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const model = new n4m.OPLSDA();
let classes;
try {
  model.fit(X_train, class_ids);
  classes = model.predictLabels(X_new);
} finally {
  model.dispose();
}
```

Use matrices with rows, cols and a row-major Float64Array named data. Use one sample per row. Give each calibration spectrum an integer class code. Keep the same columns for new samples in X_new.

**Rust (source-verified):** [`n4m::roles::Estimator::new`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/rust/n4m/src/roles.rs).

```rust
use n4m::Context;
use n4m::roles::{Estimator, FitInputs};

let ctx = Context::new()?;
let id = "models.classification.opls_da";
let inputs = FitInputs::new(x).labels(&labels);
let mut model = Estimator::new(&ctx, id, None)?;
model.fit(&ctx, &inputs)?;
let predicted_labels = model.predict_labels(&ctx, x_new)?;
```

Represent matrices with n4m::MatrixRef. x contains one sample per row. Use one integer label per row. Keep the same column order for new samples in x_new.

### Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `n_components` | `int` | `2` | Total number of latent components fitted to the calibration rows. Minimum `1`. |
| `pls_components` | `int` | `1` | Predictive count within the total. The remaining components filter orthogonal variation. Minimum `1`. |
| `scale_x` | `bool` | `true` | Divide training predictors by their sample standard deviations. |
| `scale_y` | `bool` | `true` | Divide centered class indicators by their sample standard deviations. |
| `probability` | `enum` | `"softmax"` | Choose softmax (default) or kernel Bayes (`bayes`). Evaluate calibration on independent data. Values are `softmax`, `bayes`. |

## Explanations

### Bibliographic source

Bylesjö et al. (2006). OPLS discriminant analysis. [DOI](https://doi.org/10.1002/cem.1006).

### Mathematical principle

Fit OPLS-DA to one indicator column per sorted class and select the largest fitted response. Decisions are unbounded scores. Exact ties select the first class. Filter orthogonal variation inside each training partition before extracting predictive scores. With several responses the filter targets the leading cross-covariance direction.

With indicator $Y_{ij}=1$ for class $j$ and zero otherwise, fit the centered calibration $Y = X B + E$ in model coordinates. Return the index maximizing the predicted indicator in original response units. For scores $s_j$, softmax returns $\exp(s_j)/\sum_l\exp(s_l)$. These scores are uncalibrated. Bayes normalizes $\pi_j\prod_{l=1}^{C-1} f_{jl}(s_l)$ over the $C$ classes, with training proportion $\pi_j$ and Gaussian kernel densities $f_{jl}$ fitted within class $j$. Both paths leave the decision unchanged. Bayes can prefer another class than `predict`. In the three-class PLS-DA check (seed 998, one component), this happened on 5 of 14 queries. The [caret plsda](https://rdrr.io/cran/caret/man/plsda.html) check uses unscaled indicators. OPLS-DA applies the same probability rules after orthogonal filtering.

### Appropriate uses

Classify spectra by OPLS-DA on categorical training labels.

Use with correlated predictors when a linear decision score is appropriate. Select the component count within the training partition.

### Limits and validation

The fit fails if the requested components exceed the available rank. Check the rank in each training fold.

### Implementation

The fitted rotations project new spectra without new labels. The class with the largest response wins, with ties resolved in ascending class order.

### Sources and provenance

https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/estimator/classifier_adapters.cpp; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/estimator.h

## Qualification

Comparison with [ropls::opls and predict on the positive indicator 1.34.0](https://bioconductor.org/packages/ropls).

## Catalog note

Fit OPLS-DA to one indicator column per sorted class and select the largest fitted response. Decisions are unbounded scores. Exact ties select the first class.


_See also_: [methods index](index.md).