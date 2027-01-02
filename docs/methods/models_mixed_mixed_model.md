# `mixed_model` — n4m.estimators.regression.mixed.mixed_model

_Namespace_: **`n4m.estimators.regression.mixed`** · _Fully-qualified_: `n4m.estimators.regression.mixed.mixed_model` · _Catalog id_: `models.mixed.mixed_model`

## API surface

**C ABI:** no standalone exported symbol is declared for this method.

**Python (source-verified):** [`MixedModel(*, fixed='1', random='~ 0', residual='~ units', reml=True, lower=(), upper=(), equations=(), rhs=(), start=(), max_iter=100, memory_limit=0)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L10814).

```python
from n4m.roles import MixedModel

model = MixedModel(random="~ genotype")
model.fit(y=yield_train, factors={"genotype": genotype})
predictions = model.query("predict", classify="genotype")
```

Use one response and one genotype label per plot, with repeated plots per genotype.

**R (source-verified):** [`n4m_mixed_model(fixed = "1", random = "~ 0", residual = "~ units", reml = TRUE, lower = c(), upper = c(), equations = c(), rhs = c(), start = c(), max_iter = 100L, memory_limit = 0L, data = NULL, kernels = NULL, weights = NULL, tables = NULL, knot.points = NULL)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L2353).

```r
library(n4m)
fit <- n4m_mixed_model(yield ~ 1, ~ genotype, data = plots)
predictions <- predict(fit, classify = "genotype")
```

Use one response and one genotype label per plot, with repeated plots per genotype.

**MATLAB / Octave (source-verified):** [`n4m.Estimator(...)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/Estimator.m).

```matlab
addpath('bindings/matlab');
model = n4m.Estimator('models.mixed.mixed_model', struct('random', '~ genotype'));
inputs.factors.genotype = genotype;
model.fit([], yield_train, inputs);
predictions = model.query('predict', struct('classify', 'genotype'));
delete(model);
```

Use one response and one genotype label per plot, with repeated plots per genotype.

**JavaScript / WASM (source-verified):** [`MixedModel.fit(null, yieldTrain, inputs)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L11065).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const model = new n4m.MixedModel({ random: "~ genotype" });
let predictions;
try {
  model.fit(null, yieldTrain, { factors: { genotype } });
  predictions = model.query("predict", { classify: "genotype" });
} finally {
  model.dispose();
}
```

Use matrices with rows, cols and a row-major Float64Array named data. Use one response and one genotype label per plot, with repeated plots per genotype.

**Rust (source-verified):** [`n4m::roles::Estimator::new`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/rust/n4m/src/roles.rs).

```rust
use n4m::{Context, MatrixRef};
use n4m::roles::{Estimator, FitInputs, NamedInput, Params};
let ctx = Context::new()?;
let id = "models.mixed.mixed_model";
let groups = [NamedInput::factor("genotype", &genotype)?];
let mut params = Params::new(&ctx, id)?;
params.set_string("random", "~ genotype")?;
let y = MatrixRef::row_major(&yield_train, genotype.len(), 1)?;
let inputs = FitInputs::without_x().named(&groups).y(y);
let mut model = Estimator::new(&ctx, id, Some(&params))?;
model.fit(&ctx, &inputs)?;
let keys = [NamedInput::classify("genotype")?];
let predictions = model.query(&ctx, "predict", &FitInputs::without_x().named(&keys))?;
```

Use a vector of &str genotype labels and an f64 response per plot.

### Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `fixed` | `string` | `"1"` | Response and fixed effects, defaulting to an intercept with a separate response. |
| `random` | `string` | `"~ 0"` | Random terms in formula syntax. The default has no random component. |
| `residual` | `string` | `"~ units"` | Independent plots with relative precision weights. Use dsum for trial scales, ar1(column):ar1(row) for the plots of a field or units:us(trait) for correlated traits. |
| `reml` | `bool` | `true` | Use restricted likelihood by default. Choose false for maximum likelihood when comparing different fixed designs. |
| `lower` | `double_array` | `[]` | Component minima in model order with the residual last. Equal lower and upper values fix a component. |
| `upper` | `double_array` | `[]` | Component maxima in model order. The residual must remain positive. |
| `equations` | `double_array` | `[]` | Row-major coefficients of linear equalities for independent components. Structured covariances accept bounds only. |
| `rhs` | `double_array` | `[]` | Right hand side of each equality, zero for a tie. |
| `start` | `double_array` | `[]` | Initial parameters in variance_names order including residuals and omitting any fixed display scale. |
| `max_iter` | `int` | `100` | Maximum number of likelihood iterations per start before reporting failure. Minimum `1`. Maximum `2147483647`. |
| `memory_limit` | `int` | `0` | Workspace budget in bytes. Zero leaves the budget unset. Structured models report the estimated size before optimization on refusal. Minimum `0`. |

## Explanations

### Bibliographic source

Bates et al. (2015). Fitting Linear Mixed-Effects Models Using lme4. [DOI](https://doi.org/10.18637/jss.v067.i01). Covarrubias-Pazaran (2016). Genome-Assisted Prediction of Quantitative Traits Using the R Package sommer. [DOI](https://doi.org/10.1371/journal.pone.0156744).

### Mathematical principle

Give the response and systematic effects in fixed. Give the grouping terms and any known
relationships in random. The first level of a fixed factor sets the baseline. The model
estimates the variance of each random component and the residual. Query predict for
adjusted means, contrast for differences or vpredict for a function of fitted variances.
Repeated plots share a random effect through their labels. Multiply the incidence
by a covariate for a random slope. With independent intercepts and slopes the
origin of that covariate matters. Estimate their covariance with str or us on a
polynomial basis. A relationship can be given by its sparse inverse, as
for the animal model of a large pedigree. Use dsum for trial-specific residual variances,
and ar1 on the row and the column of a field when neighbouring plots resemble each other.
Use cbind responses to model the covariance between traits measured on a plot.
Add spl of a covariate for a smooth curve around a straight line.

For observations $y$, let $X$ be the fixed design and $Z_j$ the incidence matrix for term
$j$. Its random coefficients $u_j$ have mean zero and covariance $a_j K_j$, where $a_j$
is a variance and $K_j$ is a supplied relationship or the identity. With independent
components, residual variance $e$ and positive precisions $w_i$,
$V=\sum_j a_j Z_j K_j Z_j^T+e\operatorname{diag}(1/w_i)$ is the covariance of $y$.
When relationships are given by sparse inverses $K_j^{-1}$, the fit solves the mixed
model equations instead of inverting $V$. Their matrix
$$C=\begin{pmatrix}X^TWX & X^TWZ\\ Z^TWX & Z^TWZ+\operatorname{diag}(K_j^{-1}/a_j)\end{pmatrix},
\qquad W=\operatorname{diag}(w_i)/e,$$
is sparse, and $\log|V|+\log|X^TV^{-1}X|=\log|C|+\sum_j(q_j\log a_j+\log|K_j|)-\log|W|$ for
$q_j$ effects in term $j$. The needed entries of $C^{-1}$ follow from its sparse
Cholesky factor. $X$ stands for independent fixed columns and every $a_j$ is positive.
With a covariance $\Sigma=TT^T$ between traits or places, the equations use
$u=(T\otimes I)v$ with independent parts of $v$, so $\Sigma$ can be singular.
A variance of zero is the limit. Estimates, errors and reliabilities equal those of the
dense route.
Small samples can have several maxima. A fit that ends with a variance at zero, or has
one random term, compares the likelihood at other variance ratios and climbs again from
a better one.
On a field, two plots $d$ columns and $h$ rows apart have residual covariance
$s\rho^d\phi^h$ with $|\rho|,|\phi|<1$. The inverse of $\rho^d$ along an axis is
tridiagonal, whatever the gaps between the occupied positions. The inverse for the
grid is the Kronecker product of the two, and a position without a plot is one more
unknown of the equations.
A spline is the straight line plus $\Delta(\Delta^T\Delta)^{-1}R^{1/2}u$ at the knots. The
independent effects $u$ share the variance $a_j$, $\Delta$ takes second divided differences of
the values at the knots, and $b^TRb$ is the integral of the squared second derivative for
second derivatives $b$ at the inner knots. This random part has the natural cubic
smoothing spline as its prediction, with smoothing parameter $e/a_j$. The integral uses a
scale on which the knots range over 9, and a cubic joins the knots.
For a structured term ordered by genotype then trial, replace $a_j K_j$ throughout
by $K_j \otimes G_j$, where $G_j$ is the trial covariance. In a factor model
$G_j=LL^T+D$ with loadings $L$ and diagonal specific variances $D$. Reduced rank
sets $D=0$. With several traits, each plot contributes the submatrix of $R/w_i$
for its observed traits to the residual covariance, where $R$ is the trait error matrix.
On an independent set of columns the fixed estimate is
$b=(X^T V^{-1}X)^{-1}X^T V^{-1}y$. Put $r=y-Xb$. The random prediction is
$a_j K_j Z_j^T V^{-1}r$. The negative twice log likelihood, up to constants, is
$\log|V|+r^T V^{-1}r$. Restricted likelihood adds $\log|X^T V^{-1}X|$.
For a differentiable variance function with gradient $g$, the delta standard error is
$\sqrt{g^T I^{-1}g}$ using average information $I$ in the free directions.

### Appropriate uses

Estimate adjusted means and separate sources of variation in replicated Gaussian trials.

Use one plot per row, with enough independent replication to distinguish the random
effects. Keep labels for genotypes, sites and blocks. Hold out entire genotypes when
evaluating predictions for new lines. For a trial network and two traits, see
[Write a mixed model](write_mixed_model.md).

### Limits and validation

In a network of eight genotypes, three trials and four repeats, fit yield on trial with
genotype and genotype by trial as random effects. The worked example gives variances
5.20337, 0.59069 and 0.16660. The adjusted yield of genotype A is 24.22447.
The live R comparisons use sleepstudy, oats, crossed effects, nested groups and this
network. The largest scaled component difference was 2.12e-7. An animal model with
ancestors without records agrees with sommer on every variance and animal effect.
The published spatial analyses of a barley trial are reproduced with a likelihood within
0.0002, and a spline gives the curve of mgcv. Avoid unreplicated designs with indistinguishable sources of variation and binary
responses. Standard errors condition on the fitted variance model.
Kernel export requires permission to include training information.

### Implementation

Build contrasts from labelled columns, reduce repeated plots and use the exact mixed solver. Live R comparisons cover crossed and nested factors and the oats split plot.

### Sources and provenance

https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/estimator/mixed_adapter.cpp and https://github.com/GBeurier/nirs4all-methods/blob/main/parity/genomic/mixed_roles.R

## Qualification

Comparison with [lme4::lmer 2.0-1](https://doi.org/10.18637/jss.v067.i01).

## Catalog note

Fit a Gaussian linear mixed model to labelled observations by REML or ML, then estimate means and contrasts.


_See also_: [methods index](index.md).