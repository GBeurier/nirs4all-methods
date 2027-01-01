# `aom_pls_da` — n4m.model_selection.aom_search.aom_pls_da

_Namespace_: **`n4m.model_selection.aom_search`** · _Fully-qualified_: `n4m.model_selection.aom_search.aom_pls_da` · _Catalog id_: `aom_pop.aom_pls_da`

## API surface

**C ABI:** no standalone exported symbol is declared for this method.

**Python (source-verified):** [`AOMPLSDA(*, selection='global', n_components=0, max_components=15, op_kinds=(0, 8, 8, 9, 9, 9, 7, 7, 15), param_offsets=(0, 0, 2, 4, 7, 10, 13, 14, 15, 16), op_params=(11, 2, 21, 3, 11, 2, 1, 21, 3, 1, 11, 2, 2, 1, 2, 1), cv=5, C=1, max_iter=500)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L447).

```python
from n4m.roles import AOMPLSDA

import numpy as np

class_ids = np.asarray(y_train).ravel()  # One integer class code per sample.
model = AOMPLSDA()
model.fit(X_train, class_ids)
classes = model.predict(X_new)
```

Use one sample per row. Give each calibration spectrum an integer class code. Keep the same columns for new samples in X_new.

**R (source-verified):** [`n4m_aom_pls_da(selection = "global", n_components = 0L, max_components = 15L, op_kinds = c(0L, 8L, 8L, 9L, 9L, 9L, 7L, 7L, 15L), param_offsets = c(0L, 0L, 2L, 4L, 7L, 10L, 13L, 14L, 15L, 16L), op_params = c(11.0, 2.0, 21.0, 3.0, 11.0, 2.0, 1.0, 21.0, 3.0, 1.0, 11.0, 2.0, 2.0, 1.0, 2.0, 1.0), cv = 5L, C = 1.0, max_iter = 500L)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L609).

```r
library(n4m)
spec <- n4m_aom_pls_da()
fit <- n4m_estimator_fit(spec, X_train, y = labels)
predictions <- predict(fit, X_new)
```

Use training and new spectra with the same columns in the same order. Provide integer labels for each sample.

**MATLAB / Octave (source-verified):** [`n4m.RolePipeline(steps, featureNames, options)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/RolePipeline.m).

```matlab
addpath('bindings/matlab');
step = struct('method_id', 'aom_pop.aom_pls_da');
model = n4m.RolePipeline({step});
model.fit(X_train, [], struct('labels', labels));
predictions = model.predict(X_new);
model.close();
```

Use training and new spectra with the same columns in the same order. Provide integer labels for each sample.

**JavaScript / WASM (source-verified):** [`AOMPLSDA.fit(X_train, class_ids)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L437).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const model = new n4m.AOMPLSDA();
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
let id = "aom_pop.aom_pls_da";
let inputs = FitInputs::new(x).labels(&labels);
let mut model = Estimator::new(&ctx, id, None)?;
model.fit(&ctx, &inputs)?;
let predicted_labels = model.predict_labels(&ctx, x_new)?;
```

Represent matrices with n4m::MatrixRef. x contains one sample per row. Use one integer label per row. Keep the same column order for new samples in x_new.

### Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `selection` | `enum` | `"global"` | One operator for all components, or one operator for each component. Values are `global`, `per_component`. |
| `n_components` | `int` | `0` | PLS component count. With 0 it is chosen with the operator. A fixed count that the smallest training fold cannot support is refused. Minimum `0`. |
| `max_components` | `int` | `15` | Upper bound of the search when `n_components` is 0. The bound is reduced to the rows of the smallest training fold minus one, and to the number of wavelengths. Minimum `1`. |
| `op_kinds` | `int_array` | `[0, 8, 8, 9, 9, 9, 7, 7, 15]` | Linear preprocessing operations compared by the selection. Minimum `0`. Maximum `18`. |
| `param_offsets` | `int_array` | `[0, 0, 2, 4, 7, 10, 13, 14, 15, 16]` | Boundaries separating the settings of successive operations. Minimum `0`. |
| `op_params` | `double_array` | `[11.0, 2.0, 21.0, 3.0, 11.0, 2.0, 1.0, 21.0, 3.0, 1.0, 11.0, 2.0, 2.0, 1.0, 2.0, 1.0]` | Ordered settings of the operations. |
| `cv` | `int` | `5` | Number of folds, used when no fold numbers are given. The folds are stratified, without shuffling, so they need no seed. Minimum `2`. |
| `C` | `double` | `1.0` | Inverse strength of the penalty on the head. The same value does not weigh the same with two classes and with three or more. Minimum `1e-300`. |
| `max_iter` | `int` | `500` | Largest number of Newton steps of the head. Without convergence the fit is refused. Minimum `1`. |

## Explanations

### Bibliographic source

Beurier, G., Reiter, R., Noûs, C., Rouan, L. & Cornet, D. (2026). *Reframing preprocessing selection as model-internal calibration in near-infrared spectroscopy: a large-scale benchmark of operator-adaptive PLS and Ridge models*. [arXiv:2605.13587](https://arxiv.org/abs/2605.13587). The paper reports the method but does not define its encoding, its selection criterion or its logistic head. PLS-DA: Barker, M. and Rayens, W. (2003). [DOI](https://doi.org/10.1002/cem.785).

### Mathematical principle

1. Each class becomes one column, equal to one over the square root of the class share for its rows and
   zero for the others. The spectra and the columns are centred and never scaled.
2. SIMPLS is fitted for every operator and fold. The operator and the component count with the lowest mean
   fold error are fitted again on all training rows. With `selection=per_component`, each component gets
   its own operator, chosen in sequence.
3. The PLS scores are standardized. A logistic regression where every class has the same total weight
   gives the probabilities.

The encoding reduces the weight of large classes but does not make the classes equal: a class weighs in
the PLS directions in proportion to its share. Plain 0/1 columns give the square of the share.

The default operators are the compact list of the AOM paper: identity, Savitzky-Golay smoothing (window
11 with degree 2, window 21 with degree 3), first derivative (the same two), second derivative (window 11,
degree 2), detrending of degree 1 and 2, and the central difference.

Let $\pi_c$ be the share of class $c$ in the training rows and $Y_{ic}=\pi_c^{-1/2}$ if row $i$ has class
$c$, else zero. For operator $b$ and $a$ components, let $\hat Y_{-f}(b,a)$ be the prediction by the PLS
fitted without fold $f$. The method selects the pair that minimizes

$$
\frac1F\sum_{f=1}^{F}\sqrt{\frac{1}{n_fK}\sum_{i\in f}\sum_{c=1}^{K}\bigl(Y_{ic}-\hat Y_{ic,-f}(b,a)\bigr)^2}.
$$

Let $z_i$ be the scores of the final PLS, standardized with their mean and population deviation, $n$ the
number of rows and $n_c$ the rows of class $c$. The head minimizes

$$
-\sum_{i=1}^{n}\frac{n}{K\,n_{y_i}}\log p_{y_i}(z_i)+\frac{1}{2C}\,P(\beta),
$$

with free intercepts. For three classes or more, $p$ is the softmax and $P(\beta)=\sum_c\|\beta_c\|^2$
over all classes. For two classes, one coefficient vector separates the second class from the first, and
$P(\beta)=\|\beta\|^2$. These are the conventions of scikit-learn 1.9.1. The same `C` therefore does not weigh
the same with two classes and with three: written with one vector per class, the two-class penalty is
twice as strong. The log odds of the classes are linear in the spectrum, and the first class is their
reference.

### Appropriate uses

Classify spectra with preprocessing and PLS size chosen inside the calibration, and return class probabilities.

Use this model when the best preprocessing is unknown. To measure the effect of operator selection, compare with the identity operator alone on identical folds. Evaluate the full search on independent data or in outer folds.

### Limits and validation

Default folds are stratified by class without shuffling. Each indicator is multiplied by
$\sqrt{n/n_c}$ for class size $n_c$ among $n$ rows. The logistic fit uses row weights
$n/(K n_c)$ for $K$ classes and L2 strength $1/C$. Its inputs use population standard deviations
(divisor $n$).

Savitzky–Golay filters use zeros beyond the spectrum. In the first and last half-window,
smoothing can change the level and derivatives can retain an offset. Remove offsets before
filtering or omit the affected channels afterwards.

### Implementation

The state is one affine model from the spectra to the log odds. The reference enumerates every operator, component count and fold with NumPy, R pls 2.8.5 and scikit-learn 1.9.1.

The comparison uses NumPy operator matrices, R pls 2.8-5 SIMPLS in every fold and scikit-learn 1.9.1 logistic regression on the final training scores. For per-component selection this comparison only covers cases that reduce to a single operator.

### Sources and provenance

https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/estimator/classifier_adapters.cpp; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/aom_selection.cpp; https://github.com/GBeurier/nirs4all-methods/blob/main/parity/aom_pls_da_reference.py

## Qualification

Comparison with NumPy operators, R pls::simpls.fit for every operator and fold, scikit-learn LogisticRegression 1.9.1.

## Catalog note

Select strict-linear operators and the component count of a PLS on balanced class columns by the fold RMSE, then fit a balanced logistic regression on the standardized scores. The spectra are centred and never scaled.


_See also_: [methods index](index.md).