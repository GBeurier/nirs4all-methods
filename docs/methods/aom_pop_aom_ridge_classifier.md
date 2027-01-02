# `aom_ridge_classifier` — n4m.model_selection.aom_search.aom_ridge_classifier

_Namespace_: **`n4m.model_selection.aom_search`** · _Fully-qualified_: `n4m.model_selection.aom_search.aom_ridge_classifier` · _Catalog id_: `aom_pop.aom_ridge_classifier`

## API surface

**C ABI:** no standalone exported symbol is declared for this method.

**Python (source-verified):** [`AOMRidgeClassifier(*, op_kinds=(0, 8, 8, 9, 9, 9, 7, 7, 15), param_offsets=(0, 0, 2, 4, 7, 10, 13, 14, 15, 16), op_params=(11, 2, 21, 3, 11, 2, 1, 21, 3, 1, 11, 2, 2, 1, 2, 1), alpha_grid_low=-6, alpha_grid_high=6, alpha_grid_size=50, cv=5, C=1, max_iter=500)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L577).

```python
from n4m.roles import AOMRidgeClassifier

import numpy as np

class_ids = np.asarray(y_train).ravel()  # One integer class code per sample.
model = AOMRidgeClassifier()
model.fit(X_train, class_ids)
classes = model.predict(X_new)
```

Use one sample per row. Give each calibration spectrum an integer class code. Keep the same columns for new samples in X_new.

**R (source-verified):** [`n4m_aom_ridge_classifier(op_kinds = c(0L, 8L, 8L, 9L, 9L, 9L, 7L, 7L, 15L), param_offsets = c(0L, 0L, 2L, 4L, 7L, 10L, 13L, 14L, 15L, 16L), op_params = c(11.0, 2.0, 21.0, 3.0, 11.0, 2.0, 1.0, 21.0, 3.0, 1.0, 11.0, 2.0, 2.0, 1.0, 2.0, 1.0), alpha_grid_low = -6.0, alpha_grid_high = 6.0, alpha_grid_size = 50L, cv = 5L, C = 1.0, max_iter = 500L)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L635).

```r
library(n4m)
spec <- n4m_aom_ridge_classifier()
fit <- n4m_estimator_fit(spec, X_train, y = labels)
predictions <- predict(fit, X_new)
```

Use training and new spectra with the same columns in the same order. Provide integer labels for each sample.

**MATLAB / Octave (source-verified):** [`n4m.RolePipeline(steps, featureNames, options)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/RolePipeline.m).

```matlab
addpath('bindings/matlab');
step = struct('method_id', 'aom_pop.aom_ridge_classifier');
model = n4m.RolePipeline({step});
model.fit(X_train, [], struct('labels', labels));
predictions = model.predict(X_new);
model.close();
```

Use training and new spectra with the same columns in the same order. Provide integer labels for each sample.

**JavaScript / WASM (source-verified):** [`AOMRidgeClassifier.fit(X_train, class_ids)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L582).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const model = new n4m.AOMRidgeClassifier();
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
let id = "aom_pop.aom_ridge_classifier";
let inputs = FitInputs::new(x).labels(&labels);
let mut model = Estimator::new(&ctx, id, None)?;
model.fit(&ctx, &inputs)?;
let predicted_labels = model.predict_labels(&ctx, x_new)?;
```

Represent matrices with n4m::MatrixRef. x contains one sample per row. Use one integer label per row. Keep the same column order for new samples in x_new.

### Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `op_kinds` | `int_array` | `[0, 8, 8, 9, 9, 9, 7, 7, 15]` | Linear preprocessing operations that enter the ridge together. Minimum `0`. Maximum `18`. |
| `param_offsets` | `int_array` | `[0, 0, 2, 4, 7, 10, 13, 14, 15, 16]` | Boundaries separating the settings of successive operations. Minimum `0`. |
| `op_params` | `double_array` | `[11.0, 2.0, 21.0, 3.0, 11.0, 2.0, 1.0, 21.0, 3.0, 1.0, 11.0, 2.0, 2.0, 1.0, 2.0, 1.0]` | Ordered settings of the operations. |
| `alpha_grid_low` | `double` | `-6.0` | Power of ten of the first penalty, relative to the number of operators times the number of channels. Minimum `-300.0`. Maximum `300.0`. |
| `alpha_grid_high` | `double` | `6.0` | Power of ten of the last penalty, on the same scale. Minimum `-300.0`. Maximum `300.0`. |
| `alpha_grid_size` | `int` | `50` | Number of penalties, at equal steps of the power. With 1, the penalty is the one of `alpha_grid_low`. Minimum `1`. |
| `cv` | `int` | `5` | Number of folds, used when no fold numbers are given. The folds are stratified, without shuffling, so they need no seed. Minimum `2`. |
| `C` | `double` | `1.0` | Inverse strength of the penalty on the head. The same value does not weigh the same with two classes and with three or more. Minimum `1e-300`. |
| `max_iter` | `int` | `500` | Largest number of Newton steps of the head. Without convergence the fit is refused. Minimum `1`. |

## Explanations

### Bibliographic source

Beurier, G., Reiter, R., Noûs, C., Rouan, L. & Cornet, D. (2026). *Reframing preprocessing selection as model-internal calibration in near-infrared spectroscopy: a large-scale benchmark of operator-adaptive PLS and Ridge models*. [arXiv:2605.13587](https://arxiv.org/abs/2605.13587). Ridge: Hoerl, A. and Kennard, R. (1970). [DOI](https://doi.org/10.1080/00401706.1970.10488634). Held-out outputs for the logistic head: Platt, J. (1999). Probabilistic outputs for support vector machines and comparisons to regularized likelihood methods.

### Mathematical principle

1. Each class becomes one column, equal to one over the square root of the class share for its rows and
   zero for the others, as in `aom_pls_da`.
2. Every operator is applied to the centred spectra. Each result is scaled to a mean square of one, and all
   of them enter one ridge regression side by side. The centring and the scales are fitted again in every
   fold. The penalty with the lowest mean fold error is kept, and the ridge is fitted again on all rows.
3. The head is a logistic regression where every class has the same total weight. It learns from the
   standardized held-out ridge outputs of the folds, not from the outputs of the rows that fitted the
   ridge.

When channels outnumber samples, the ridge can fit the training labels closely. Training
the logistic model on those fitted values can produce overconfident probabilities.

The default operators are those of `aom_pls_da`: identity, Savitzky-Golay smoothing (window 11 with
degree 2, window 21 with degree 3), first derivative (the same two), second derivative (window 11,
degree 2), detrending of degree 1 and 2, and the central difference.

Let $X$ be the centred spectra with $p$ channels, $A_b$ the matrix of operator $b=1,\ldots,B$ and
$Z=[s_1XA_1\,|\cdots|\,s_BXA_B]$, where $s_b$ gives block $b$ a mean square of one. Let $\pi_c$ be the share
of class $c$ and $Y_{ic}=\pi_c^{-1/2}$ if row $i$ has class $c$, else zero. For a grid value $g$ the ridge
minimizes

$$
\|Y-\bar Y-ZW\|_F^2+\alpha\|W\|_F^2,\qquad \alpha=Bp\,10^{g}.
$$

$Bp$ is the mean diagonal of $ZZ^\top$, so the same grid suits any number of channels and operators. The
selected penalty minimizes the mean over the folds of the root mean squared error on all class columns.

Let $t_i$ be the output for row $i$ of the ridge fitted without the fold of row $i$, and $z_i$ this output
standardized with the mean and the population deviation over all rows. With $n$ rows, $K$ classes and $n_c$
rows of class $c$, the head minimizes

$$
-\sum_{i=1}^{n}\frac{n}{K\,n_{y_i}}\log p_{y_i}(z_i)+\frac{1}{2C}\,P(\beta),
$$

with the conventions of scikit-learn that the page of `aom_pls_da` describes. A new spectrum goes through
the ridge fitted on all rows, the same standardization and the head. Its log odds are linear in the
spectrum, and the first class is their reference.

### Appropriate uses

Classify spectra with one ridge on several preprocessings at once, and return class probabilities.

Use this model when the operators should enter one calibration together. Each class must appear in at least two folds. With few observations per class, check probability calibration on independent data.

### Limits and validation

Default folds are stratified by class without shuffling. Each indicator is multiplied by
$\sqrt{n/n_c}$ for class size $n_c$ among $n$ rows. The logistic fit uses row weights
$n/(K n_c)$ for $K$ classes and L2 strength $1/C$. Its inputs use population standard deviations
(divisor $n$).

The same held-out predictions select the ridge penalty and fit the logistic model. Assess
probabilities in an outer validation loop.

Savitzky–Golay filters use zeros beyond the spectrum. In the first and last half-window,
smoothing can change the level and derivatives can retain an offset. Remove offsets before
filtering or omit the affected channels afterwards.

### Implementation

The state is one affine model from the spectra to the log odds. The reference enumerates every penalty and fold with NumPy and scikit-learn 1.9.1.

The comparison uses NumPy operator matrices and scikit-learn 1.9.1 ridge and logistic regression. The logistic model learns from out-of-fold predictions. Check whether `selected_candidate_id` is 0 or `alpha_grid_size - 1` before extending the penalty range.

### Sources and provenance

https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/estimator/classifier_adapters.cpp; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/aom_superblock.cpp; https://github.com/GBeurier/nirs4all-methods/blob/main/parity/aom_ridge_classifier_reference.py

## Qualification

Comparison with NumPy operators, scikit-learn Ridge for every penalty and fold, scikit-learn LogisticRegression 1.9.1.

## Catalog note

Fit one ridge on the outputs of all strict-linear operators, each scaled to unit mean square, for balanced class columns. The penalty has the lowest mean fold RMSE. A balanced logistic regression on the standardized held-out ridge outputs gives the probabilities.


_See also_: [methods index](index.md).