# `rkhs` — n4m.estimators.regression.genomic.rkhs

_Namespace_: **`n4m.estimators.regression.genomic`** · _Fully-qualified_: `n4m.estimators.regression.genomic.rkhs` · _Catalog id_: `models.genomic.rkhs`

## API surface

**C ABI:** no standalone exported symbol is declared for this method.

**Python (source-verified):** [`RKHS(*, gamma=1, reml=True)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L4491).

```python
from n4m.roles import RKHS

model = RKHS()
model.fit(X_train, y_train)
predictions = model.predict(X_new)
```

Use one sample per row. Put the corresponding measured responses in y_train. Keep the same columns for new samples in X_new.

**R (source-verified):** [`n4m_rkhs(gamma = 1.0, reml = TRUE)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L1311).

```r
library(n4m)
spec <- n4m_rkhs()
fit <- n4m_estimator_fit(spec, X_train, y = y_train)
predictions <- predict(fit, X_new)
```

Supply marker doses from 0 to 2, with the same markers in the same order for new samples. Match the response to the sample rows.

**MATLAB / Octave (source-verified):** [`n4m.RolePipeline(steps, featureNames, options)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/RolePipeline.m).

```matlab
addpath('bindings/matlab');
step = struct('method_id', 'models.genomic.rkhs');
model = n4m.RolePipeline({step});
model.fit(X_train, y_train);
predictions = model.predict(X_new);
model.close();
```

Supply marker doses from 0 to 2, with the same markers in the same order for new samples. Match the response to the sample rows.

**JavaScript / WASM (source-verified):** [`RKHS.fit(X_train, y_train)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L4758).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const model = new n4m.RKHS();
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
let id = "models.genomic.rkhs";
let inputs = FitInputs::new(x).y(y);
let mut model = Estimator::new(&ctx, id, None)?;
model.fit(&ctx, &inputs)?;
let predictions = model.predict(&ctx, x_new)?;
```

Represent matrices with n4m::MatrixRef. x contains one sample per row. y holds the corresponding measured responses. Keep the same column order for new samples in x_new.

### Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `gamma` | `double` | `1.0` | Positive inverse bandwidth multiplying the normalized squared distance. Larger values shorten the range of similarity. Minimum `0`. |
| `reml` | `bool` | `true` | Use restricted likelihood when true or full maximum likelihood when false. |

## Explanations

### Bibliographic source

Gianola and van Kaam (2008). Reproducing kernel Hilbert spaces regression methods for genomic assisted prediction of quantitative traits. DOI [10.1534/genetics.107.084285](https://doi.org/10.1534/genetics.107.084285).

### Mathematical principle

Count each training genotype once when centering marker doses. Supply repeated genotype identifiers in groups and relative plot precisions in sample_weight. Discard constant or unobserved markers and fill missing calls with training means. A new row is compared with the original training genotypes, whose marker values are included only in an explicitly authorized export.

For observed dose $x_{ij}$ of genotype $i$ at locus $j$, set $m_{ij}=x_{ij}-2p_j$, where
$p_j$ is half the observed training mean. Missing calls give zero. With
$c=\sum_j 2p_j(1-p_j)$ and centered rows $m_i$, set
$K_{ik}=\exp(-\gamma\|m_i-m_k\|^2/c)$.

Let $Z$ assign plots to genotypes. With genetic variance $a$, residual variance $e$ and
relative precisions $w_i$, the plot covariance is $V=aZKZ^T+e\operatorname{diag}(1/w_i)$.
For a candidate with similarity vector $k_*$, the prediction is
$b+a k_*^T Z^T V^{-1}(y-\mathbf{1}b)$, where $b$ is the estimated common intercept and
$y$ the response. The genomic fraction at unit precision is $a/(a+e)$ because $K_{ii}=1$.

### Appropriate uses

Predict total genetic value from a Gaussian measure of similarity between genotypes.

Use this regression when similar marker profiles may share nonlinear effects. Select the
bandwidth inside the training folds. Keep repeated plots of a genotype in the same fold.
A large inverse bandwidth can leave an unfamiliar candidate with almost no similarity to
training lines, so its prediction approaches the fitted intercept. Query predict with X
on a live fit for the mean, prediction error variance, genetic prediction error variance
and reliability. Imported point models omit the uncertainty factors. For a labelled
relationship see [Write a mixed model](write_mixed_model.md).

### Limits and validation

For example, at a normalized squared distance of one and gamma equal to one, similarity is
about 0.368. An identical marker profile has similarity one. The training BLUP is the
genetic part of the prediction. There is no single slope per marker. Compare held-out
predictions with an additive fit on exactly the same genotypes.

### Implementation

Diagonalize the scaled training covariance and use cross-kernel rows for new genotypes. Export requires N4M_EXPORT_ALLOW_TRAINING_ROWS.

### Sources and provenance

https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/genomic/prediction.cpp and https://github.com/GBeurier/nirs4all-methods/blob/main/parity/genomic/marker_roles.R

## Qualification

Comparison with [rrBLUP::mixed.solve 4.6.3](https://cran.r-project.org/package=rrBLUP).

## Catalog note

Predict total genetic value with a Gaussian kernel on centered allele doses. Supply diploid doses in [0, 2] with NaN for missing calls.


_See also_: [methods index](index.md).