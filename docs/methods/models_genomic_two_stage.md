# `two_stage` — n4m.estimators.regression.genomic.two_stage

_Namespace_: **`n4m.estimators.regression.genomic`** · _Fully-qualified_: `n4m.estimators.regression.genomic.two_stage` · _Catalog id_: `models.genomic.two_stage`

## API surface

**C ABI:** no standalone exported symbol is declared for this method.

**Python (source-verified):** [`TwoStage(*, fixed='trial', random='~ vm(genotype, K)', stage_variance=(), variance=(), reml=True, max_iter=100)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L10759).

```python
from n4m.roles import TwoStage

model = TwoStage()
model.fit(X_train, y_train, factors={"genotype": genotype, "trial": trial})
predictions = model.predict(X_new)
```

Supply a marker row and a yield per plot, with replication of genotypes in each trial.

**R (source-verified):** [`n4m_two_stage(fixed = "trial", random = "~ vm(genotype, K)", stage_variance = c(), variance = c(), reml = TRUE, max_iter = 100L)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L2346).

```r
library(n4m)
spec <- n4m_two_stage()
fit <- n4m_estimator_fit(spec, X_train, y_train,
                         factors = list(genotype = genotype, trial = trial))
predictions <- predict(fit, X_new)
```

Supply a marker row and a yield per plot, with replication of genotypes in each trial.

**MATLAB / Octave (source-verified):** [`n4m.Estimator(...)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/Estimator.m).

```matlab
addpath('bindings/matlab');
aux.factors.genotype = genotype;
aux.factors.trial = trial;
model = n4m.Estimator('models.genomic.two_stage');
model.fit(X_train, y_train, aux);
predictions = model.predict(X_new);
delete(model);
```

Supply a marker row and a yield per plot, with replication of genotypes in each trial.

**JavaScript / WASM (source-verified):** [`TwoStage.fit(...)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L11007).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const model = new n4m.TwoStage();
let predictions;
try {
  model.fit(XTrain, yTrain, { factors: { genotype, trial } });
  predictions = model.predict(XNew);
} finally {
  model.dispose();
}
```

Use matrices with rows, cols and a row-major Float64Array named data. Supply a marker row and a yield per plot, with replication of genotypes in each trial.

**Rust (source-verified):** [`n4m::roles::Estimator::new`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/rust/n4m/src/roles.rs).

```rust
use n4m::Context;
use n4m::roles::{FitInputs, NamedInput, Estimator};
let ctx = Context::new()?;
let id = "models.genomic.two_stage";
let labels = [
    NamedInput::factor("genotype", &genotype)?,
    NamedInput::factor("trial", &trial)?,
];
let mut model = Estimator::new(&ctx, id, None)?;
let inputs = FitInputs::new(x_train).y(y_train).named(&labels);
model.fit(&ctx, &inputs)?;
let predictions = model.predict(&ctx, x_new)?;
```

Supply a marker row and a yield per plot, with replication of genotypes in each trial. Use MatrixRef views and &str labels.

### Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `fixed` | `string` | `"trial"` | Second-stage fixed formula, with a trial effect unless changed. Use 1 for a common mean. |
| `random` | `string` | `"~ vm(genotype, K)"` | Genomic term written as vm(genotype, K). The additive relationship K comes from X. |
| `stage_variance` | `double_array` | `[]` | Fixed field variances, block if present then residual, common or repeated by trial in ascending label order. An empty vector estimates them separately by REML. |
| `variance` | `double_array` | `[]` | One fixed genetic variance or an empty vector to estimate it. |
| `reml` | `bool` | `true` | Use restricted likelihood in stage two, or full likelihood if false. |
| `max_iter` | `int` | `100` | Maximum iterations in each likelihood fit. Minimum `1`. Maximum `2147483647`. |

## Explanations

### Bibliographic source

Piepho et al. (2012). A stage-wise approach for the analysis of multi-environment trials. [DOI](https://doi.org/10.1002/bimj.201100219).

### Mathematical principle

Fit genotype as fixed within each trial. Keep the means, their full covariance and the
trial offsets. Apply the second-stage fixed formula to predictors constant within each
genotype and trial. Fit the genomic relationship calculated from one row per genotype.

Stack the means $m$ and write $C=LL^T$ for their block diagonal error covariance.
For design matrices $F$ and $Z$, fit $L^{-1}m=L^{-1}F b+L^{-1}Z u+e$, where
$u$ has covariance $aK$ and $e$ has covariance $I$. Fixing the latter scale to one
retains the absolute field error. The likelihood includes the change of variables.

### Appropriate uses

Predict genetic values from replicated field trials while retaining the uncertainty of their adjusted means.

Supply a marker row, genotype, trial and response for each plot. Repeats of a genotype
must have identical calls. Use the optional block factor for independent random blocks
within trials. The example in [Write a mixed model](write_mixed_model.md) shows why
means from the same trial can have correlated errors.

### Limits and validation

With known variances a weighted, blocked example reproduces the joint one-stage
predictions and prediction error variances to rounding. Estimated field variances
give a plug-in analysis. Refit both stages after removing validation plots. This
procedure assumes independent trials and excludes spatial residual structures.

### Implementation

The native stages calculation uses the generic labelled role interface.

### Sources and provenance

https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/genomic/stages.cpp and https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/tests/test_breeding_roles.py

## Qualification

Comparison with NumPy dense one-stage GLS 1.26.4.

## Catalog note

Fit trial BLUEs and carry their full error covariance into a genomic mixed model.


_See also_: [methods index](index.md).