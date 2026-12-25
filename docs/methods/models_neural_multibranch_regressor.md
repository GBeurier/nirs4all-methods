# `multibranch_regressor` — n4m.estimators.neural.multibranch_regressor

_Namespace_: **`n4m.estimators.neural`** · _Fully-qualified_: `n4m.estimators.neural.multibranch_regressor` · _Catalog id_: `models.neural.multibranch_regressor`

## API surface

**C ABI:** no standalone exported symbol is declared for this method.

**Python (source-verified):** [`MultibranchRegressor(*, branch_kinds=(), branch_shapes=(), filters=4, kernel_size=5, pool_size=2, embedding_dim=8, head_hidden=8, epochs=100, batch_size=16, learning_rate=0.01, weight_decay=0.0001, seed=None)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L4410).

```python
from n4m.roles import MultibranchRegressor

model = MultibranchRegressor()
model.fit(X_train, y_train)
predictions = model.predict(X_new)
transformed = model.transform(X_new)
```

Use one sample per row. Put the corresponding measured responses in y_train. Keep the same columns for new samples in X_new.

**R (source-verified):** [`n4m_multibranch_regressor(branch_kinds = c(), branch_shapes = c(), filters = 4L, kernel_size = 5L, pool_size = 2L, embedding_dim = 8L, head_hidden = 8L, epochs = 100L, batch_size = 16L, learning_rate = 0.01, weight_decay = 0.0001, seed = NULL)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L1305).

```r
library(n4m)
spec <- n4m_multibranch_regressor()
fit <- n4m_estimator_fit(spec, X_train, y = y_train)
predictions <- predict(fit, X_new)
```

Use training and new spectra with the same columns in the same order. Match the response to the sample rows.

**MATLAB / Octave (source-verified):** [`n4m.RolePipeline(steps, featureNames, options)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/RolePipeline.m).

```matlab
addpath('bindings/matlab');
step = struct('method_id', 'models.neural.multibranch_regressor');
model = n4m.RolePipeline({step});
model.fit(X_train, y_train);
predictions = model.predict(X_new);
model.close();
```

Use training and new spectra with the same columns in the same order. Match the response to the sample rows.

**JavaScript / WASM (source-verified):** [`MultibranchRegressor.fit(X_train, y_train)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L4805).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const model = new n4m.MultibranchRegressor();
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
let id = "models.neural.multibranch_regressor";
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
| `branch_kinds` | `int_array` | `[]` | Dense or convolutional processing used for each feature block. Minimum `0`. Maximum `2`. |
| `branch_shapes` | `int_array` | `[]` | Spatial and channel dimensions defining the structure of each convolutional block. Minimum `1`. |
| `filters` | `int` | `4` | Number of learnable filters per convolutional branch. Minimum `1`. Maximum `64`. |
| `kernel_size` | `int` | `5` | Width of each convolutional kernel along its spatial axes. Minimum `1`. Maximum `31`. |
| `pool_size` | `int` | `2` | Width of the nonoverlapping average pooling regions. Minimum `1`. Maximum `16`. |
| `embedding_dim` | `int` | `8` | Number of features contributed by each branch to the common regression head. Minimum `1`. Maximum `256`. |
| `head_hidden` | `int` | `8` | Width of the optional hidden layer after concatenating branch features. Minimum `0`. Maximum `256`. |
| `epochs` | `int` | `100` | Number of training passes through the calibration set. Minimum `0`. Maximum `100000`. |
| `batch_size` | `int` | `16` | Number of calibration rows used for one stochastic optimizer update. Minimum `1`. Maximum `1048576`. |
| `learning_rate` | `double` | `0.01` | Step size used by Adam to update the neural network weights. Minimum `0.0`. Maximum `10.0`. |
| `weight_decay` | `double` | `0.0001` | Strength of the weight penalty during optimization. Minimum `0.0`. Maximum `10.0`. |
| `seed` | `int` (optional) | `0` | Seed that makes random draws reproducible. |

A parameter that a call leaves unset (`None` in Python, `NULL` in R) takes the default of this table.

## Explanations

### Bibliographic source

Implementation-specific compact architecture; no single canonical paper is asserted. Its components follow standard references: LeCun, Bottou, Bengio & Haffner (1998), *Gradient-based learning applied to document recognition*, Proceedings of the IEEE 86, 2278-2324, https://doi.org/10.1109/5.726791 (convolution and backpropagation); Kingma & Ba (2015), *Adam: a method for stochastic optimization*, https://arxiv.org/abs/1412.6980; Loshchilov & Hutter (2019), *Decoupled weight decay regularization*, https://arxiv.org/abs/1711.05101. No deep-learning framework parity is claimed.

### Mathematical principle

X concatenates ordered blocks; each block feeds one branch. A dense branch maps its standardized block to an embedding e_b = act(W_b x_b + c_b). A conv1d branch applies a valid convolution with F filters of length K, a leaky ReLU act (slope 0.01), non-overlapping average pooling of width P and a dense embedding. A conv2d branch does the same on an H x W x C block with F kernels C x K x K and P x P pooling. Embeddings are concatenated in block order and a common head (optional hidden layer with act, then a linear output) predicts the standardized targets. All kernels, embeddings and head weights are trained jointly by backpropagation of the mean squared error with Adam and decoupled weight decay for a fixed number of epochs; the model after the last epoch is returned.

### Appropriate uses

Teaching and small-sample studies of intermediate (mid-level) fusion of several measurements of the same samples, for example spectra plus marker dosages or spectra plus small images, and per-source CNN baselines with a single branch.

### Limits and validation

Small fixed architecture without early stopping or internal validation: epochs and every other hyperparameter must be fixed a priori or chosen inside a training scope, never on a retained test set. Networks can overfit or underperform linear models on small or linear data. Marker order is not a physical convolution axis, so markers should use a dense branch. Fit refuses NaN or infinity (no imputation). Images are not resized; the declared H x W x C must match the block. Bounded to 2,000,000 parameters; CPU only, no pretrained backbone. Results are deterministic for a build without floating-point contraction; other builds agree to rounding.

### Implementation

The native models.neural.multibranch_regressor estimator (regressor and transformer) runs cpp/src/core/neural/multibranch_network.cpp through the adapter in cpp/src/core/estimator/neural_adapters.cpp and the shared n4m_estimator_* lifecycle; strided inputs are copied to row-major. branch_kinds (0 dense, 1 conv1d, 2 conv2d) and branch_shapes (3 integers per branch) declare the branches against the optional blocks fit input. Standardization is fitted on training rows only (dense per column, conv1d per block, conv2d per channel, y per target). PCG64 seeds He/Glorot initialization and the per-epoch minibatch permutation. transform returns the learned embeddings; the fit result holds loss_history. The MBN1 N4ME block stores architecture, scaling and weights so import predicts without refitting. ABI 2.22.0 is unchanged.

### Sources and provenance

https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/neural/multibranch_network.cpp; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/estimator/neural_adapters.cpp; https://github.com/GBeurier/nirs4all-methods/blob/main/catalog/methods/models.neural.multibranch_regressor.yaml; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/tests/test_multibranch_regressor.cpp

## Catalog note

Jointly trained multibranch neural regressor for intermediate (mid-level) multisource fusion through the shared n4m_estimator_* role API, ABI 2.22.0 unchanged. X is the concatenation of ordered blocks (optional blocks fit input; absent = one block). Each block feeds one branch declared by branch_kinds (0 dense, 1 conv1d, 2 conv2d; empty = all dense) and branch_shapes (3 ints per branch: dense/conv1d [width,1,1], conv2d HWC [H,W,C]). Branches: dense layer, or valid convolution + leaky ReLU + average pooling + dense embedding; embeddings are concatenated and a common head (optional hidden layer) regresses standardized y. All kernels, embeddings and head weights are trained jointly by backpropagation of MSE with Adam and decoupled weight decay, PCG64-seeded He/Glorot initialization and per-epoch Fisher-Yates minibatch order, for a fixed number of epochs (no early stopping, no validation split). Input/target standardization is fitted on training rows only (dense per column, conv1d per block, conv2d per channel). Transform returns the learned embeddings; the fit result holds loss_history. Fit refuses NaN/Inf (complete-data profile). No GPU, pretrained backbone or deep-learning framework parity claim.


_See also_: [methods index](index.md).