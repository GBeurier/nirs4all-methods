# `linear_ridge_stack` — n4m.ensemble.linear_ridge_stack

_Namespace_: **`n4m.ensemble`** · _Fully-qualified_: `n4m.ensemble.linear_ridge_stack` · _Catalog id_: `aom_pop.linear_ridge_stack`

## API surface

**C ABI:** no standalone exported symbol is declared for this method.

**Python (source-verified):** [`LinearRidgeStackRegressor(*, operators=None, alphas=None, meta_alphas=None, cv=3, fold_ids=None, inner_cv=3)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/_impl/linear_ridge_stack.py#L97).

```python
from n4m.ensemble import LinearRidgeStackRegressor

model = LinearRidgeStackRegressor().fit(X_train, y_train)
predictions = model.predict(X_new)
```

Pair calibration spectra with measured responses. Keep the same columns for new samples.

### Parameters

| Parameter | Type | Default | Meaning |
|---|---|---|---|
| `operators` | `sequence or None` | `None` | One ridge fit per operator. The default uses the ten [calibration operators](aom_calibration.md) on raw spectra, without SNV or MSC. |
| `alphas` | `array or None` | `None` | Base penalties. The default multiplies 50 logarithmically spaced factors from 1e-6 to 1e6 by the sum of population variances of the training columns. |
| `meta_alphas` | `array or None` | `None` | Penalties for the final ridge. The same rule uses the out-of-fold predictions. |
| `cv` | `int` | `3` | Number of outer folds for base predictions and final tuning. |
| `fold_ids` | `array or None` | `None` | Outer fold number for each row, starting at zero. |
| `inner_cv` | `int` | `3` | Folds for tuning each base model within an outer training set. |

## Explanations

### Bibliographic source

Beurier, G., Reiter, R., Noûs, C., Rouan, L. & Cornet, D. (2026). *Reframing preprocessing selection as model-internal calibration in near-infrared spectroscopy: a large-scale benchmark of operator-adaptive PLS and Ridge models*. [arXiv:2605.13587](https://arxiv.org/abs/2605.13587).

### Mathematical principle

For each outer fold, tune a ridge model per operator on the training rows. Use its predictions for the held-out rows as inputs to a final ridge model. Refit each base model on all calibration rows.

If $Z_{ij}$ is the held-out prediction for sample $i$ and operator $j$, fit $y_i=b+\sum_j Z_{ij}w_j$ with penalty $\alpha\sum_j w_j^2$. The final prediction applies the same weights to the refitted models.

### Appropriate uses

Combine linear calibrations whose preprocessing views make complementary prediction errors.

Combine complementary linear preprocessing operators. Assess the whole stack on independent data, since the final ridge already uses the out-of-fold predictions for training.

### Limits and validation

Exact cross-validation pools all held-out residuals into one RMSE.

The default folds are contiguous groups of rows without shuffling. For sorted data, supply fold
numbers or shuffle independent samples first.

Savitzky–Golay filters use zeros beyond the spectrum. In the first and last half-window,
smoothing can change the level and derivatives can retain an offset. Remove offsets before
filtering or omit the affected channels afterwards.

See the [portable fixed-view
recipe](../parity/portable_stack_recipes.md#fixed-view-ridge-recipe) for the qualified
singleton-grid profile and the scope of its evidence.

### Implementation

`n4m.ensemble.LinearRidgeStackRegressor` orchestrates native Ridge sweeps and `n4m_ensemble_linear_stack_compress`; it has no standalone fit C ABI symbol.

### Sources and provenance

https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/_impl/linear_ridge_stack.py; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/linear_stack.cpp

## Catalog note

The fitted stack can be exported as one coefficient vector and an intercept with `export_affine()`.

_Timing benchmark_: `benchmarks/cross_binding/bench_aom_calibration_contract.py`


_See also_: [methods index](index.md).