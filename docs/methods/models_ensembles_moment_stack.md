# `moment_stack` — n4m.ensemble.moment_stack

_Namespace_: **`n4m.ensemble`** · _Fully-qualified_: `n4m.ensemble.moment_stack` · _Catalog id_: `models.ensembles.moment_stack`

## API surface

**C ABI:** no standalone exported symbol is declared for this method.

**Python (source-verified):** [`moment_stack(X, y, **kwargs)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/_impl/native.py#L8927).

```python
from n4m.ensemble import moment_stack

model = moment_stack(X_train, y_train)
predictions = model.predict(X_new)
```

Pair calibration spectra with measured responses. Keep the same columns for new samples.

### Parameters

| Name | Type | Default | Notes |
|------|------|---------|-------|
| `X` | `matrix` | `required` | Calibration spectra, one per row. |
| `y` | `matrix` | `required` | Measured responses of the same rows. |
| `base_models` | `sequence[str]` | `("ridge", "pls", "pcr", "continuum", "ecr", "cppls")` | Allowed bases. `continuum_regression` aliases `continuum`. |
| `cv` | `int` | `5` | Outer OOF folds used for the meta-model. |
| `fold_ids` | `array or None` | `None` | Explicit train-only fold ids. |
| `inner_cv` | `int` | `3` | Inner CV for the PLS sweep base. |
| `meta_alpha` | `float` | `1e-6` | Ridge penalty for the meta-model. |
| `ridge_alpha` | `float` | `0.1` | Ridge base penalty. |
| `n_components` | `int` | `3` | Component count for PCR/continuum/ECR/CPPLS and max PLS grid when `pls_components=None`. |
| `pls_components` | `sequence[int] or None` | `None` | Explicit PLS component grid. |
| `cppls_gamma` | `float` | `0.5` | CPPLS gamma. |
| `continuum_alpha` | `float` | `0.5` | Stone-Brooks continuum parameter in [0, 1). |
| `ecr_alpha` | `float` | `0.5` | ECR alpha. |
| `center_x` | `bool or None` | `None` | Center each column of `X`. Passed to the models that accept it. |
| `scale_x` | `bool or None` | `False` | Scale each column of `X`. Passed to the models that accept it. |
| `center_y` | `bool or None` | `None` | Center `y`. Passed to the models that accept it. |
| `scale_y` | `bool or None` | `False` | Scale `y`. Passed to the models that accept it. |
| `cuda_pls_parallel_folds` | `bool or None` | `None` | Fit the PLS folds in parallel on the GPU. |
| `cuda_pls_min_device_features` | `int or None` | `None` | Smallest number of variables sent to the GPU. |
| `cuda_pls_many_batched` | `bool or None` | `None` | Group the PLS fits on the GPU. |

## Explanations

### Bibliographic source

Wolpert, D. H. (1992). [Stacked generalization](https://doi.org/10.1016/S0893-6080(05)80023-1).

Breiman, L. (1996). [Stacked regressions](https://doi.org/10.1007/BF00117832).

### Mathematical principle

The default base models are ridge, PLS, PCR, continuum regression, ECR and CPPLS. Fit each on the outer training rows and predict the omitted rows. Tune the PLS component count within each training fold. Fit ridge on the resulting prediction columns with an intercept and no column scaling. Refit the base models on all rows for prediction.

With base out-of-fold predictions in columns of $P$ and responses $Y$, fit the ridge meta-model $Y\approx PW+b$ for weights $W$ and intercept $b$. At prediction time, replace the out-of-fold columns with predictions from the base models refitted on all calibration rows.

### Appropriate uses

Combine complementary calibration models by training a ridge fit on their out-of-fold predictions.

Use complementary linear calibrations on a common sample set. Highly correlated predictions can make the weights unstable.

### Limits and validation

The ridge meta-model fits the same rows used to compute `oof_rmse_`. This value measures its training error. Use an outer validation loop or independent samples to assess the complete stack.

### Implementation

Pass the model settings as keyword arguments to `moment_stack(X, y, **kwargs)` or to the `MomentStack` constructor.

The ridge coefficients may have either sign and need not sum to one.

### Sources and provenance

https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/ensemble.py; https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/_impl/moment_facade.py

## Catalog note

The meta-model fits ridge on held-out predictions. New samples use the base models refitted on all calibration rows.

_Timing benchmark_: `benchmarks/cross_binding/bench_moment_stack_timing.py`


_See also_: [methods index](index.md).