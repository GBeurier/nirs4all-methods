# `hybrid_gblup` — n4m.estimators.regression.genomic.hybrid_gblup

_Namespace_: **`n4m.estimators.regression.genomic`** · _Fully-qualified_: `n4m.estimators.regression.genomic.hybrid_gblup` · _Catalog id_: `models.genomic.hybrid_gblup`

## API surface

**C ABI:** no standalone exported symbol is declared for this method.

**Python (source-verified):** [`HybridGBLUP(*, fixed='1', variance=(), reml=True, max_iter=100)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L10734).

```python
from n4m.roles import HybridGBLUP

model = HybridGBLUP()
model.fit(X_train, y_train, factors={"mother": mother, "father": father})
predictions = model.predict(X_new)
```

Concatenate maternal and paternal marker counts per plot. Supply disjoint parent labels.

**R (source-verified):** [`n4m_hybrid_gblup(fixed = "1", variance = c(), reml = TRUE, max_iter = 100L)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L2337).

```r
library(n4m)
spec <- n4m_hybrid_gblup()
fit <- n4m_estimator_fit(spec, X_train, y_train,
                         factors = list(mother = mother, father = father))
predictions <- predict(fit, X_new)
```

Concatenate maternal and paternal marker counts per plot. Supply disjoint parent labels.

**MATLAB / Octave (source-verified):** [`n4m.Estimator(...)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/Estimator.m).

```matlab
addpath('bindings/matlab');
aux.factors.mother = mother;
aux.factors.father = father;
model = n4m.Estimator('models.genomic.hybrid_gblup');
model.fit(X_train, y_train, aux);
predictions = model.predict(X_new);
delete(model);
```

Concatenate maternal and paternal marker counts per plot. Supply disjoint parent labels.

**JavaScript / WASM (source-verified):** [`HybridGBLUP.fit(...)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L10970).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const model = new n4m.HybridGBLUP();
let predictions;
try {
  model.fit(XTrain, yTrain, { factors: { mother, father } });
  predictions = model.predict(XNew);
} finally {
  model.dispose();
}
```

Use matrices with rows, cols and a row-major Float64Array named data. Concatenate maternal and paternal marker counts per plot. Supply disjoint parent labels.

**Rust (source-verified):** [`n4m::roles::Estimator::new`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/rust/n4m/src/roles.rs).

```rust
use n4m::Context;
use n4m::roles::{FitInputs, NamedInput, Estimator};
let ctx = Context::new()?;
let id = "models.genomic.hybrid_gblup";
let labels = [
    NamedInput::factor("mother", &mother)?,
    NamedInput::factor("father", &father)?,
];
let mut model = Estimator::new(&ctx, id, None)?;
let inputs = FitInputs::new(x_train).y(y_train).named(&labels);
model.fit(&ctx, &inputs)?;
let predictions = model.predict(&ctx, x_new)?;
```

Concatenate maternal and paternal marker counts per plot. Supply disjoint parent labels. Use MatrixRef views and &str labels.

### Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `fixed` | `string` | `"1"` | Formula for known plot effects. With no query predictors the fitted fixed design is averaged across observed plots. |
| `variance` | `double_array` | `[]` | Supply maternal, paternal, specific and residual variances in that order to hold them fixed. An empty vector estimates all four. |
| `reml` | `bool` | `true` | Estimate variances by restricted likelihood, or by full likelihood if false. |
| `max_iter` | `int` | `100` | Maximum number of likelihood iterations. Minimum `1`. Maximum `2147483647`. |

## Explanations

### Bibliographic source

Technow et al. (2014). Genome properties and prospects of genomic prediction of hybrid performance in a breeding program of maize. [DOI](https://doi.org/10.1534/genetics.114.165860).

### Mathematical principle

Estimate marker frequencies once per observed parent within each pool. Center diploid
doses and fill missing calls at the training mean. Fit maternal and paternal general
combining ability and specific combining ability. The three columns of the prediction
result called effects add to the genetic contribution. The mean also includes fixed effects.

For crosses $(i,j)$ and $(k,l)$ with parental relationships $A$ and $B$, the genetic
covariance is $a A_{ik}+b B_{jl}+c A_{ik}B_{jl}$. In each pool the relationship is
$ZZ^T / (2\sum_s p_s(1-p_s))$ for centered doses $Z$ and allele frequencies $p_s$.
The residual variance for a plot of weight $w$ is $e/w$.

### Appropriate uses

Predict an untested single cross using the marker profiles of its two inbred parents.

Use two disjoint pools and repeated plots. Each row of X contains the mother's marker
counts followed by the father's in the same locus order. Supply one mother and one father
label per row. See [Write a mixed model](write_mixed_model.md) for a worked cross.

### Limits and validation

The live sommer comparison withholds a complete cross. A separate dense calculation
checks its mean and prediction error variance. Use direct single crosses only. Shared
parents between pools, reciprocal crosses, outbred parents and polyploids require
different models. Export includes parent calls and needs explicit consent.

### Implementation

The native crosses calculation uses the generic labelled role interface.

### Sources and provenance

https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/genomic/crosses.cpp and https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/tests/test_breeding_roles.py

## Qualification

Comparison with [sommer::mmes 4.5.32](https://doi.org/10.1371/journal.pone.0156744).

## Catalog note

Predict single crosses with two parental additive relationships and their product.


_See also_: [methods index](index.md).