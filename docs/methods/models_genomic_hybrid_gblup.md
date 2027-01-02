# `hybrid_gblup` — n4m.estimators.regression.genomic.hybrid_gblup

_Namespace_: **`n4m.estimators.regression.genomic`** · _Fully-qualified_: `n4m.estimators.regression.genomic.hybrid_gblup` · _Catalog id_: `models.genomic.hybrid_gblup`

## API surface

**C ABI:** no standalone exported symbol is declared for this method.

**Python (source-verified):** [`HybridGBLUP(*, fixed='1', variance=(), reml=True, max_iter=100, pools='separate', parents='inbred', reciprocal='none')`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L10734).

```python
from n4m.roles import HybridGBLUP

model = HybridGBLUP()
model.fit(X_train, y_train, factors={"mother": mother, "father": father})
predictions = model.predict(X_new)
```

Concatenate maternal and paternal marker counts per plot. Mothers and fathers belong to two pools without a common label.

**R (source-verified):** [`n4m_hybrid_gblup(fixed = "1", variance = c(), reml = TRUE, max_iter = 100L, pools = "separate", parents = "inbred", reciprocal = "none")`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L2337).

```r
library(n4m)
spec <- n4m_hybrid_gblup()
fit <- n4m_estimator_fit(spec, X_train, y_train,
                         factors = list(mother = mother, father = father))
predictions <- predict(fit, X_new)
```

Concatenate maternal and paternal marker counts per plot. Mothers and fathers belong to two pools without a common label.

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

Concatenate maternal and paternal marker counts per plot. Mothers and fathers belong to two pools without a common label.

**JavaScript / WASM (source-verified):** [`HybridGBLUP.fit(...)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L10976).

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

Use matrices with rows, cols and a row-major Float64Array named data. Concatenate maternal and paternal marker counts per plot. Mothers and fathers belong to two pools without a common label.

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

Concatenate maternal and paternal marker counts per plot. Mothers and fathers belong to two pools without a common label. Use MatrixRef views and &str labels.

### Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `fixed` | `string` | `"1"` | Formula for known plot effects. With no query predictors the fitted fixed design is averaged across observed plots. |
| `variance` | `double_array` | `[]` | Supply the variances in the order of variance_names, residual last, to hold them fixed. An empty vector estimates all of them. |
| `reml` | `bool` | `true` | Estimate variances by restricted likelihood, or by full likelihood if false. |
| `max_iter` | `int` | `100` | Maximum number of likelihood iterations. Minimum `1`. Maximum `2147483647`. |
| `pools` | `enum` | `"separate"` | Keep mothers and fathers in separate pools, or share one pool in which a parent can take both roles. Values are `separate`, `shared`. |
| `parents` | `enum` | `"inbred"` | Accept inbred parents with doses 0 and 2 only, or any dose from 0 to 2. Values are `inbred`, `any`. |
| `reciprocal` | `enum` | `"none"` | Differences between reciprocal crosses in a shared pool. A fit that estimates variances refuses a component that the crosses cannot separate from the others. Values are `none`, `general`, `full`. |

## Explanations

### Bibliographic source

Technow et al. (2014). Genome properties and prospects of genomic prediction of hybrid performance in a breeding program of maize. [DOI](https://doi.org/10.1534/genetics.114.165860). Griffing (1956). Concept of general and specific combining ability in relation to diallel crossing systems. [DOI](https://doi.org/10.1071/BI9560463). Cockerham and Weir (1977). Quadratic analyses of reciprocal crosses. [DOI](https://doi.org/10.2307/2529312).

### Mathematical principle

Estimate marker frequencies once per observed parent, within each separate pool or over
the shared pool. Center diploid doses and fill missing calls at the training mean.
Separate pools have one general combining ability (GCA) per mother, one per father and a
specific combining ability (SCA) per cross. A shared pool has one GCA per parent, and one
SCA for a cross and its reciprocal. Reciprocal crosses can differ when `reciprocal` is
`general`, which adds the effect of a parent as mother minus its effect as father, or
`full`, which also adds an effect specific to the direction of each cross.

The columns of the prediction result called effects follow the order of variance_names
and add to the genetic contribution. The mean also includes fixed effects.

Plants of a cross differ when a parent is heterozygous. The optional covariate plants
gives the number of plants in each record and adds their sampling variance. Without it,
records are means of many plants. Predictions always concern the mean of the cross.

The relationship is $K=ZZ^T/d$ with $d=2\sum_s p_s(1-p_s)$ for centered doses $Z$ and
allele frequencies $p_s$. For crosses $(i,j)$ and $(k,l)$ of separate pools with
relationships $A$ and $B$, the genetic covariance is
$a A_{ik}+b B_{jl}+c A_{ik}B_{jl}$. For a shared pool it is the sum of four terms.

- General, $g\,(K_{ik}+K_{il}+K_{jk}+K_{jl})$.
- Specific, $s\,(K_{ik}K_{jl}+K_{il}K_{jk})$.
- General reciprocal, $r\,(K_{ik}-K_{il}-K_{jk}+K_{jl})$.
- Specific reciprocal, $t\,(K_{ik}K_{jl}-K_{il}K_{jk})$.

The residual variance for a plot of weight $w$ is $e/w$. For $n$ plants, a gamete of
parent $i$ adds $h_i/n$ to each general term, where $h_i=\sum_s x_{is}(2-x_{is})/d$ for
doses $x_{is}$. The products gain the corresponding cross terms. The marker effects have
independent priors, so linkage does not change this variance in separate pools. In a
shared pool the specific terms also contain the product of two gametes at the same loci,
which is calculated for unlinked loci.

### Appropriate uses

Predict untested crosses from the marker profiles of their parents.

Each row of X contains the mother's marker counts followed by the father's in the same
locus order. Supply one mother and one father label per row, with replicated plots.
Keep `pools="separate"` for two groups without a common parent, such as two heterotic pools.
Use `pools="shared"` for a diallel, where a parent can be mother in one cross and father
in another. A self is a cross of a parent with itself. Add an indicator of the selfs to
`fixed` to model their inbreeding depression.

With `parents="any"` a dose can take any value from 0 to 2. The mother of a three-way
cross is then the single cross itself, and its expected dose is the mean of its two
parents. The same rule covers double crosses and top crosses with a tester.
See [Write a mixed model](write_mixed_model.md) for two worked examples.

### Limits and validation

The live sommer comparisons withhold a complete cross from a factorial and from a diallel.
Dense calculations from explicit marker and marker-pair effects check the mean and the
prediction error variance of the cross, and the mean of every term. An enumeration of all
gametes checks the variance between plants.

REML needs enough crosses per parent to separate general and specific effects. A missing
call counts with the mean heterozygosity of its parent, in proportion to the heterozygosity
expected from the frequency of the marker, at most complete. A reciprocal term that only
differs from zero by rounding counts as zero. Polyploids and residual parental
effects without markers require different models. Export includes parent calls and needs
explicit consent.

### Implementation

The native crosses calculation uses the generic labelled role interface.

### Sources and provenance

https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/genomic/crosses.cpp and https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/tests/test_breeding_roles.py

## Qualification

Comparison with [sommer::mmes 4.5.32](https://doi.org/10.1371/journal.pone.0156744).

## Catalog note

Predict crosses from the marker profiles of their parents, with general, specific and reciprocal effects.


_See also_: [methods index](index.md).