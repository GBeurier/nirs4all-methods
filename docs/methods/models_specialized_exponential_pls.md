# `exponential_pls` — n4m.estimators.regression.online.exponential_pls

_Namespace_: **`n4m.estimators.regression.online`** · _Fully-qualified_: `n4m.estimators.regression.online.exponential_pls` · _Catalog id_: `models.specialized.exponential_pls`

## API surface

**C ABI:** no standalone exported symbol is declared for this method.

**Python (source-verified):** [`ExponentialPLS(*, n_components=2, forgetting_factor=1, scale_x=True, scale_y=True)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L5575).

```python
from n4m.roles import ExponentialPLS

model = ExponentialPLS()
model.fit(X_train, y_train)
predictions = model.predict(X_new)
transformed = model.transform(X_new)
```

Use one sample per row. Put the corresponding measured responses in y_train. Keep the same columns for new samples in X_new.

**R (source-verified):** [`n4m_exponential_pls(n_components = 2L, forgetting_factor = 1.0, scale_x = TRUE, scale_y = TRUE)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L1495).

```r
library(n4m)
spec <- n4m_exponential_pls()
fit <- n4m_estimator_fit(spec, X_train, y = y_train)
predictions <- predict(fit, X_new)
```

Use training and new spectra with the same columns in the same order. Match the response to the sample rows.

**MATLAB / Octave (source-verified):** [`n4m.RolePipeline(steps, featureNames, options)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/RolePipeline.m).

```matlab
addpath('bindings/matlab');
step = struct('method_id', 'models.specialized.exponential_pls');
model = n4m.RolePipeline({step});
model.fit(X_train, y_train);
predictions = model.predict(X_new);
model.close();
```

Use training and new spectra with the same columns in the same order. Match the response to the sample rows.

**JavaScript / WASM (source-verified):** [`ExponentialPLS.fit(X_train, y_train)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L5953).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const model = new n4m.ExponentialPLS();
let predictions, transformed;
try {
  model.fit(X_train, y_train);
  predictions = model.predict(X_new);
  transformed = model.transform(X_new);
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
let id = "models.specialized.exponential_pls";
let inputs = FitInputs::new(x).y(y);
let mut model = Estimator::new(&ctx, id, None)?;
model.fit(&ctx, &inputs)?;
let predictions = model.predict(&ctx, x_new)?;
let transformed = model.transform(&ctx, x_new)?;
```

Represent matrices with n4m::MatrixRef. x contains one sample per row. y holds the corresponding measured responses. Keep the same column order for new samples in x_new.

### Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `n_components` | `int` | `2` | Number of latent regression directions. Minimum `1`. |
| `forgetting_factor` | `double` | `1.0` | Multiplier of older moments in (0,1]. One weights all rows equally. Minimum `0.0`. Maximum `1.0`. |
| `scale_x` | `bool` | `true` | Divide centered predictors by weighted population standard deviations. |
| `scale_y` | `bool` | `true` | Divide centered targets by weighted population standard deviations. |

## Explanations

### Bibliographic source

Dayal and MacGregor (1997). Recursive exponentially weighted PLS and its applications to adaptive control and prediction. [DOI](https://doi.org/10.1016/S0959-1524(97)80001-7).

### Mathematical principle

For rows $i=1,\ldots,n$ in time order, the weight is $f^{n-i}$ with $f$ equal to `forgetting_factor`. The means, standard deviations and cross-products all use these weights. Divide weighted sums of squared deviations by the sum of weights. Fit PLS to the resulting moments.

With old mass $m$ and decay $f$, let $b=fm$. The new mass is $b+1$. Add $(x-\mu_x)/(b+1)$ to the old mean and similarly for y. Using deviations from the old means, update $C_{xy}$ to $f C_{xy}+b(x-\mu_x)(y-\mu_y)^T/(b+1)$.

### Appropriate uses

Fit a calibration giving recent samples more influence than older samples.

Supply a chronological training stream. Tune the decay in forward validation and avoid fitting moments on future rows. The final model predicts on independent rows.

### Limits and validation

Every fit begins a new stream. The final predictor retains no continuation state. A factor near zero can leave too few informative rows for the requested rank.

### Implementation

Each update uses a rank-one correction to the discounted cross-products. The independent weighted IKPLS comparison reconstructs every row weight explicitly.

### Sources and provenance

https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/model.cpp; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/estimator.h

## Qualification

Comparison with [ikpls.numpy.PLS(algorithm=2, ddof=0) with geometric weights 6.3.0](https://ikpls.readthedocs.io/en/latest/source/numpy.html).

## Catalog note

Order the rows chronologically. Each fit starts a new series and retains the final calibration for prediction.


_See also_: [methods index](index.md).