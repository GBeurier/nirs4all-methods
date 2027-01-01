# `moment_stack` — Stacking linear calibrations

_Group_: **Ensemble** · _Registry tolerance_: `n/a`

## Description

`MomentStack` builds a small linear meta-model over out-of-fold
predictions from the following base models.

- Ridge (`Ridge`)
- PLS via `MomentSweepRegressor(heads=("pls", ...))`
- PCR (`PCR`)
- Continuum regression (`ContinuumRegression`)
- ECR (`ECR`)
- CPPLS (`CPPLS`)

The base models are fit only on training folds when producing OOF predictions.
The final reusable estimator refits the same base models on all training rows,
then applies a small Ridge meta-model on their predictions.

The ridge meta-model fits the same rows used to compute `oof_rmse_`. This value measures its training error. Use an outer validation loop or independent samples to assess the complete stack.

## Parameters

| Name | Type | Default | Notes |
|------|------|---------|-------|
| `base_models` | sequence[str] | `("ridge", "pls", "pcr", "continuum", "ecr", "cppls")` | Allowed bases. `continuum_regression` aliases `continuum`. |
| `cv` | `int` | `5` | Outer OOF folds used for the meta-model. |
| `fold_ids` | array-like or `None` | `None` | Explicit train-only fold ids. |
| `inner_cv` | `int` | `3` | Inner CV for the PLS sweep base. |
| `meta_alpha` | `float` | `1e-6` | Ridge penalty for the meta-model. |
| `ridge_alpha` | `float` | `0.1` | Ridge base penalty. |
| `n_components` | `int` | `3` | Component count for PCR/continuum/ECR/CPPLS and max PLS grid when `pls_components=None`. |
| `pls_components` | sequence[int] or `None` | `None` | Explicit PLS component grid. |
| `cppls_gamma` | `float` | `0.5` | CPPLS gamma. |
| `continuum_alpha` | `float` | `0.5` | Stone-Brooks continuum parameter in [0, 1). |
| `ecr_alpha` | `float` | `0.5` | ECR alpha. |
| `center_x`, `scale_x`, `center_y`, `scale_y` | bool or `None` | `None`, `False`, `None`, `False` | Passed to models that accept them. |
| `cuda_pls_parallel_folds`, `cuda_pls_min_device_features`, `cuda_pls_many_batched` | bool, int, bool | `None` | Optional GPU settings for PLS folds, minimum feature count and batching. |

## Usage

```python
from n4m.ensemble import MomentStack, moment_stack

model = moment_stack(
    X_train,
    y_train,
    base_models=("ridge", "pcr", "pls"),
    cv=5,
    inner_cv=3,
    n_components=3,
    scale_x=False,
)

same_model_type = MomentStack(
    base_models=("ridge", "pcr", "pls"),
    cv=5,
    inner_cv=3,
    n_components=3,
    scale_x=False,
).fit(X_train, y_train)

y_pred = model.predict(X_test)
diagnostics = model.get_diagnostics()
```

Key fitted attributes:

- `base_model_names_`
- `base_models_`
- `base_oof_predictions_`
- `oof_predictions_`
- `meta_coefficients_`
- `intercept_`
- `oof_rmse_`
- `rmse_`
- `base_oof_diagnostics_`
- `base_final_diagnostics_`

## Background

Wolpert, D. H. (1992). [Stacked generalization](https://doi.org/10.1016/S0893-6080(05)80023-1).

Breiman, L. (1996). [Stacked regressions](https://doi.org/10.1007/BF00117832).
