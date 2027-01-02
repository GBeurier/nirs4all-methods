# `gblup` — n4m.estimators.regression.genomic.gblup

_Namespace_: **`n4m.estimators.regression.genomic`** · _Fully-qualified_: `n4m.estimators.regression.genomic.gblup` · _Catalog id_: `models.genomic.gblup`

## API surface

**C ABI:** no standalone exported symbol is declared for this method.

**Python (source-verified):** [`GBLUP(*, relationship='additive', by_segment=False, method='exact', n_probes=32, solver_tol=1e-08, max_iter=500, seed=375, memory_limit=0, reml=True)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L4348).

```python
from n4m.roles import GBLUP

model = GBLUP()
model.fit(X_train, y_train)
predictions = model.predict(X_new)
```

Use one sample per row. Put the corresponding measured responses in y_train. Keep the same columns for new samples in X_new.

**R (source-verified):** [`n4m_gblup(relationship = "additive", by_segment = FALSE, method = "exact", n_probes = 32L, solver_tol = 1e-08, max_iter = 500L, seed = 375L, memory_limit = 0L, reml = TRUE)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L1285).

```r
library(n4m)
spec <- n4m_gblup()
fit <- n4m_estimator_fit(spec, X_train, y = y_train)
predictions <- predict(fit, X_new)
```

Supply marker doses from 0 to 2, with the same markers in the same order for new samples. Match the response to the sample rows.

**MATLAB / Octave (source-verified):** [`n4m.RolePipeline(steps, featureNames, options)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/RolePipeline.m).

```matlab
addpath('bindings/matlab');
step = struct('method_id', 'models.genomic.gblup');
model = n4m.RolePipeline({step});
model.fit(X_train, y_train);
predictions = model.predict(X_new);
model.close();
```

Supply marker doses from 0 to 2, with the same markers in the same order for new samples. Match the response to the sample rows.

**JavaScript / WASM (source-verified):** [`GBLUP.fit(X_train, y_train)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L4658).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const model = new n4m.GBLUP();
let predictions;
try {
  model.fit(X_train, y_train);
  predictions = model.predict(X_new);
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
let id = "models.genomic.gblup";
let inputs = FitInputs::new(x).y(y);
let mut model = Estimator::new(&ctx, id, None)?;
model.fit(&ctx, &inputs)?;
let predictions = model.predict(&ctx, x_new)?;
```

Represent matrices with n4m::MatrixRef. x contains one sample per row. y holds the corresponding measured responses. Keep the same column order for new samples in x_new.

### Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `relationship` | `enum` | `"additive"` | Choose additive counts, variance-standardized counts, or an additive term plus dominance or epistasis. Dominance requires integer calls. Values are `additive`, `standardized`, `additive_dominance`, `additive_epistasis`. |
| `by_segment` | `bool` | `false` | Fit the selected terms separately for each label in feature_groups, in order of first occurrence. Every segment needs variation. |
| `method` | `enum` | `"exact"` | Exact likelihood or stochastic restricted likelihood. Approximation supports additive, standardized and additive with dominance. Values are `exact`, `approximate`. |
| `n_probes` | `int` | `32` | Number of random sign vectors for stochastic traces and Lanczos log determinants. Minimum `2`. Maximum `2147483646`. |
| `solver_tol` | `double` | `1e-08` | Required relative residual for preconditioned conjugate gradients, strictly between zero and one. Minimum `0`. Maximum `1`. |
| `max_iter` | `int` | `500` | Iteration limit for each Krylov solve or quadrature run. Minimum `1`. Maximum `2147483647`. |
| `seed` | `int` | `375` | Seed for the common probes held fixed during optimization. Minimum `0`. |
| `memory_limit` | `int` | `0` | Maximum estimated additional array bytes for the exact fit. Zero leaves the limit unset. Exceeding it stops the fit. Minimum `0`. |
| `reml` | `bool` | `true` | Estimate variances by restricted likelihood when true or full maximum likelihood when false. |

## Explanations

### Bibliographic source

VanRaden (2008). Efficient methods to compute genomic predictions. DOI [10.3168/jds.2007-0980](https://doi.org/10.3168/jds.2007-0980). Vitezica, Varona and Legarra (2013). On the additive and dominant variance and covariance of individuals within the genomic selection scope. [DOI](https://doi.org/10.1534/genetics.113.155176). Jiang and Reif (2015). Modeling epistasis in genomic selection. [DOI](https://doi.org/10.1534/genetics.115.177907).

### Mathematical principle

Estimate frequencies once per training genotype, discard constant or unobserved markers and
replace missing calls by the training mean. Fit one variance per relationship and one residual
variance. Relative plot precisions enter through sample_weight. Optional feature_groups split
the markers into segments with separate normalizations.

Additive fits return marker slopes. Adding dominance or epistasis predicts total genetic value.
These fits retain one marker row per training genotype. Sharing that state requires explicit
permission to export training rows.

Write $p_j$ for half the observed mean dose at locus $j$, $v_j=2p_j(1-p_j)$ and
$M_{ij}=x_{ij}-2p_j$ for genotype $i$. Missing calls contribute zero. For $m$ retained loci,
the additive relationship is $A=MM^T/\sum_j v_j$. Standardization gives
$M\operatorname{diag}(1/v_j)M^T/m$. For dominance, code calls 0, 1 and 2 as
$-2p_j^2$, $v_j$ and $-2(1-p_j)^2$, respectively, with zero for missing calls. Call the
resulting matrix $D$. Add $DD^T/\sum_j v_j^2$ for dominance or the elementwise product
$A\circ A$ for epistasis.

Let $Z$ assign plots to genotypes, $K_l$ denote relationship $l$, $a_l$ its variance,
$e$ the residual variance and $w_i$ the positive plot weights. The response has mean
$\mathbf{1}b$ and covariance $V=Z(\sum_l a_l K_l)Z^T+e\operatorname{diag}(1/w_i)$.
For the fitted intercept $b$, put $z=Z^TV^{-1}(y-\mathbf{1}b)$.
The training contribution is $a_l K_l z$. For a single additive term the raw dose slopes
are $a_1 M^Tz/\sum_j v_j$. Add their dot product with a centered candidate to $b$.
The reported genomic fraction is $\sum_l a_l/(\sum_l a_l+e)$ for unit kernel diagonals
and unit plot precision. It includes every fitted genetic term.

### Appropriate uses

Predict breeding values or total genetic values from diploid marker doses and measured phenotypes.

Use one row per plot and a single response. Pass a genotype identifier in groups for repeated
plots. Calls must agree within genotype, including the missing positions. Withhold entire
genotypes when evaluating prediction of new lines. Keep alleles and marker order fixed.
This fit includes a common intercept. For additional field effects see
[Write a mixed model](write_mixed_model.md). On a live exact fit, query predict with X
for the mean, prediction error variance, genetic prediction error variance and reliability.
Approximate fits and imported point models cannot return those errors.

### Limits and validation

For example, two plots of the first genotype and one of the second use groups [1, 1, 2].
Their marker frequencies count each genotype once. Repeat this pattern across the panel.
A genotype observed twice with unit weights contributes twice the precision of a single plot.

Read variance components in segment order, additive first for a pair, with the residual last.
Each row of blup gives one genetic term in first-genotype order. Marker effects describe only
the linear contribution. Exact sampling errors use inverse free average information and are
unavailable at active bounds or singular information. Approximate fits report Monte Carlo
errors separately from sampling errors. Compare several seeds before interpreting small
differences. These errors exclude truncation bias and residual solver error.

### Implementation

Reduce weighted plots before solving. A single linear term can use the smaller marker space. The linear state stores the intercept, training means and slopes. Nonlinear export requires N4M_EXPORT_ALLOW_TRAINING_ROWS.

### Sources and provenance

https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/genomic/prediction.cpp and https://github.com/GBeurier/nirs4all-methods/blob/main/parity/genomic/marker_roles.R

## Qualification

Comparison with [rrBLUP::mixed.solve and A.mat 4.6.3](https://cran.r-project.org/package=rrBLUP).

## Catalog note

Estimate genomic breeding values from marker relationships with a common intercept and relative plot precisions. Supply diploid doses in [0, 2] with NaN for missing calls.


_See also_: [methods index](index.md).