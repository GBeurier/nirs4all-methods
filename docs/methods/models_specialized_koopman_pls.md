# `koopman_pls` — n4m.estimators.regression.latent.koopman_pls

_Namespace_: **`n4m.estimators.regression.latent`** · _Fully-qualified_: `n4m.estimators.regression.latent.koopman_pls` · _Catalog id_: `models.specialized.koopman_pls`

## API surface

**C ABI:** no standalone exported symbol is declared for this method.

**Python (source-verified):** [`KoopmanPLS(*, n_components=2, standardize=True, feature_map='identity', degree=2, include_original=True, n_random_features=100, gamma=0, seed=None, horizon=0)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L5537).

```python
from n4m.roles import KoopmanPLS

model = KoopmanPLS()
model.fit(X_train, y_train)
predictions = model.predict(X_new)
transformed = model.transform(X_new)
```

Use one sample per row. Put the corresponding measured responses in y_train. Keep the same columns for new samples in X_new.

**R (source-verified):** [`n4m_koopman_pls(n_components = 2L, standardize = TRUE, feature_map = "identity", degree = 2L, include_original = TRUE, n_random_features = 100L, gamma = 0.0, seed = NULL, horizon = 0L)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L1499).

```r
library(n4m)
spec <- n4m_koopman_pls()
fit <- n4m_estimator_fit(spec, X_train, y = y_train)
predictions <- predict(fit, X_new)
```

Use training and new spectra with the same columns in the same order. Match the response to the sample rows.

**MATLAB / Octave (source-verified):** [`n4m.RolePipeline(steps, featureNames, options)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/RolePipeline.m).

```matlab
addpath('bindings/matlab');
step = struct('method_id', 'models.specialized.koopman_pls');
model = n4m.RolePipeline({step});
model.fit(X_train, y_train);
predictions = model.predict(X_new);
model.close();
```

Use training and new spectra with the same columns in the same order. Match the response to the sample rows.

**JavaScript / WASM (source-verified):** [`KoopmanPLS.fit(X_train, y_train)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L5967).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const model = new n4m.KoopmanPLS();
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
let id = "models.specialized.koopman_pls";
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
| `n_components` | `int` | `2` | Number of PLS components, which is also the number of rows and columns of the dynamics matrix. Minimum `1`. |
| `standardize` | `bool` | `true` | Divide the centred predictors and responses by their training population deviations. The features of the map are centred but never scaled. |
| `feature_map` | `enum` | `"identity"` | Features on which the PLS is fitted: the variables, the powers of each variable, or random cosines for a Gaussian kernel. Values are `identity`, `polynomial`, `rbf`. |
| `degree` | `int` | `2` | Highest power of each variable. There are no products between variables. Minimum `1`. |
| `include_original` | `bool` | `true` | Keep the first power with the higher ones. |
| `n_random_features` | `int` | `100` | Number of random cosines. The error against the Gaussian kernel falls with its square root. Minimum `1`. |
| `gamma` | `double` | `0.0` | Coefficient of the Gaussian kernel. Zero uses one over the number of variables. Minimum `0.0`. |
| `seed` | `int` (optional) | `0` | Seed of the random frequencies and offsets. The same seed gives the same model in every language. Minimum `0`. |
| `horizon` | `int` | `0` | Number of time steps between the spectrum and the predicted response. Zero predicts at the time of the spectrum. Minimum `0`. |

A parameter that a call leaves unset (`None` in Python, `NULL` in R) takes the default of this table.

## Explanations

### Bibliographic source

PLS regression: Wold, S., Sjöström, M. and Eriksson, L. (2001). PLS-regression: a basic tool of
chemometrics. Chemometrics and Intelligent Laboratory Systems 58, 109–130.
[DOI](https://doi.org/10.1016/S0169-7439(01)00155-1).

Dynamics: Williams, M. O., Kevrekidis, I. G. and Rowley, C. W. (2015). A data-driven approximation of the
Koopman operator: extending dynamic mode decomposition. Journal of Nonlinear Science 25, 1307–1346.
[DOI](https://doi.org/10.1007/s00332-015-9258-5).

Random features: Rahimi, A. and Recht, B. (2007). Random features for large-scale kernel machines. Advances
in Neural Information Processing Systems 20.
[Publication](https://papers.nips.cc/paper/3182-random-features-for-large-scale-kernel-machines).

### Mathematical principle

1. The spectra are centred and scaled, then mapped to features: the variables themselves, their powers, or
   random cosines that approximate a Gaussian kernel.
2. A PLS regression on the centred features gives the scores and the response.
3. Every pair of training rows of one series that are one time step apart shows how the scores move. Least
   squares on these pairs gives one linear matrix. This is extended dynamic mode decomposition with the
   scores as observables.
4. The matrix, applied as many times as there are steps in `horizon`, moves the scores of a new spectrum
   forward, and the PLS turns them into a response.

Each step is published. No publication was found that describes them together, or that uses the name
Koopman PLS. The dynamics has no effect on the PLS directions: they follow the response only.

Let $x$ be a spectrum of $p$ variables, standardized to $z$ with the mean and the population deviation of the
training rows. The feature map $\psi(z)$ is one of

$$
z,\qquad (z,z^2,\ldots,z^g),\qquad \sqrt{2/D}\,\cos(\Omega^\top z+b),
$$

where powers apply to each variable, $g$ is the degree and $D$ the number of random features. The entries of
the $p\times D$ matrix $\Omega$ are normal with variance $2\gamma$ and those of $b$ are uniform on
$[0,2\pi)$. The product of two such rows approximates $\exp(-\gamma\|z-z'\|^2)$.

With $\bar\psi$ the mean feature row and $R$ the PLS rotations, the scores and the response are

$$
t=R^\top(\psi(z)-\bar\psi),\qquad \hat y=\bar y+C^\top t,
$$

where $\bar y$ is the mean response and $C$ holds the response loadings in the unit of the response.

Let $\mathcal P$ be the pairs $(i,j)$ of training rows of one series with $j$ one step after $i$. The
dynamics is

$$
F=\arg\min_{F}\sum_{(i,j)\in\mathcal P}\|t_j-F\,t_i\|^2,\qquad F^\top=G^{+}A,\qquad
G=\sum_{(i,j)\in\mathcal P} t_i t_i^\top,\qquad A=\sum_{(i,j)\in\mathcal P} t_i t_j^\top,
$$

with $G^{+}$ the pseudoinverse. The forecast $h$ steps after a spectrum is $\bar y+C^\top F^{h}t$. An
eigenvalue $\lambda$ of $F$ describes a motion that is multiplied by $|\lambda|$ at each step and turns by
$\arg\lambda$. Above one in absolute value, the forecasts grow with $h$.

### Appropriate uses

Calibrate spectra measured over time with PLS, describe how the PLS scores evolve, and predict the response some time steps later.

Use for spectra acquired at regular intervals from a process, a reaction or a storage trial, when the
evolution of the scores or a forecast is the question. Give the series and the time of every training row.

For a prediction at the time of the spectrum, this method brings nothing new. With `feature_map=identity`
the predictions are those of PLS regression. With `feature_map=rbf` they approximate kernel PLS with a
Gaussian kernel. What it adds is the matrix of the dynamics and the forecast. The random features also avoid the
matrix of all pairs of training rows that kernel PLS needs.

Compare a forecast with the last prediction carried forward, on later rows or on complete series left out.

### Limits and validation

Eight stored cases cover the three maps, one and two responses, one to three series, rows in random order
with some of them lost, and forecasts of zero to four steps. The largest absolute differences from
scikit-learn and PyDMD are 5.0e-14 on the scores, 5.9e-15 on the dynamics and 2.5e-14 on the predictions.

Noiseless spectra of a linear system with a known matrix give back its eigenvalues to 4.6e-16 and its
response 1, 5 and 20 steps later to 1.8e-15.

### Implementation

`groups` names the series of every training row and `external_parameter` gives its time, counted in steps. The
rows can come in any order. Without `external_parameter`, the rows of a series are taken as consecutive, in
their order: do not omit it when rows were removed or shuffled, as in a cross-validation. A new spectrum
needs neither input.

A random validation fold breaks pairs: with 80 % of the rows, about 64 % of the pairs remain. Leave out blocks
of time or complete series.

The fit result holds `dynamics`, `score_coefficients`, `intercept` and `n_pairs`. The transform gives the
scores. Without more pairs than components, `dynamics` is absent and a forecast is refused. Two rows of
one series with the same time are refused.

**No complete reference exists.** On 25 December 2026 a search of the web, PyPI, CRAN and Crossref found
no publication and no independent program for PLS scores followed by Koopman dynamics. The reference composes
published packages: scikit-learn 1.9.1 for the map and the PLS, PyDMD 2025.8.1 for the dynamics and the
forecast.

**Random features and kernel PLS.** On one simulated set (80 training rows, 20 variables, three components, five
seeds), the held-out predictions differ from those of kernel PLS with the same `gamma` by 0.341, 0.124, 0.041
and 0.014 (root mean square) for 100, 1,000, 10,000 and 100,000 features. The predictions had a standard
deviation of 0.63. With 100 features the prediction error was 0.649, against 0.578 for kernel PLS.

**The mean.** The dynamics applies to centred scores, so a forecast far ahead of a damped system returns to the
training mean. Use series that vary around a common mean.

### Sources and provenance

https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/koopman_pls.cpp; https://github.com/GBeurier/nirs4all-methods/blob/main/parity/koopman_pls_reference.py

## Qualification

Comparison with scikit-learn PLSRegression on the feature map, PyDMD DMD on its scores 2025.8.1.

## Catalog note

Use groups to identify each series and external_parameter to supply times in steps. Without explicit times, consecutive rows of a series are one step apart. The horizon gives the number of steps ahead to predict.


_See also_: [methods index](index.md).