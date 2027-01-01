# sweep_run

Cross-validation scores each Ridge penalty or PLS component count by the square root of
the mean squared error over all held-out rows and targets. The result gives every score
and selects the first candidate with the lowest RMSE. Unless `score_only=True`, it
refits that candidate on all rows and returns coefficients and predictions.

The five default folds are contiguous blocks of rows. Sorted data can give misleading
scores. Shuffle independent samples first or supply `fold_ids` that respect the sampling
design. Use independent validation to estimate error after selection.

Ridge minimizes $\|Y_c-X_s B\|_F^2+\lambda\|B\|_F^2$ with a sum of squared residuals. By
default each training fold centres the responses and standardizes predictors using the
population SD (divisor $n_{\rm train}$). With `scale_x=False` the penalty applies in the
original predictor units.

## C inputs

```c
n4m_model_selection_sweep_run(
    ctx, cfg, X, Y,
    cv,
    fold_ids, n_fold_ids,
    ridge_lambdas, n_ridge_lambdas,
    pls_components, n_pls_components,
    heads_mask,
    out_result)
```

`heads_mask` bits:

- `1`: Ridge
- `2`: PLS

When `fold_ids` is `NULL` and `n_fold_ids == 0`, contiguous balanced folds are
generated from `cv`. When `fold_ids` is provided, its length must equal
`n_samples`. Use each integer from zero through `cv - 1` at least once.

## Outputs

Double matrices:

- `candidate_scores` `(n_candidates, 4)`: `candidate_id`, `head_id`, `param`,
  `cv_rmse`
- `oof_predictions` `(n_samples, n_targets)` for the selected candidate
- `predictions` `(n_samples, n_targets)` from the selected candidate refit on
  all rows
- `coefficients` `(n_features, n_targets)`
- `intercept` `(1, n_targets)`
- `x_mean`, `x_scale`, `y_mean`

Int vectors:

- `fold_ids`

Scalars:

- `selected_candidate_id`
- `selected_head_id`
- `selected_param`
- `selected_cv_rmse`
- `n_candidates`
- `n_pls_moment_candidates`
- `n_pls_moment_cv_fits`
- `n_pls_moment_host_cv_fits`
- `n_pls_moment_cuda_device_cv_fits`
- `n_pls_materialized_cv_fits`
- `n_pls_moment_final_fits`
- `n_pls_moment_host_final_fits`
- `n_pls_moment_cuda_device_final_fits`
- `n_pls_materialized_final_fits`
- `score_only`
- `cv`
- `n_samples`
- `n_features`
- `n_targets`

## Python

```python
from n4m.model_selection.sweep import sweep_run

res = sweep_run(
    X,
    y,
    cv=5,
    ridge_lambdas=[0.01, 0.1, 1.0, 10.0],
    pls_components=[2, 4, 6],
    heads=("ridge", "pls"),
    scale_x=False,
)
```

With explicit folds:

```python
res = sweep_run(
    X,
    y,
    fold_ids=fold_ids,
    ridge_lambdas=[0.1, 1.0],
    scale_x=False,
)
```

For broad ranking passes, skip selected-model output buffers:

```python
scores = sweep_run(
    X,
    y,
    cv=5,
    pls_components=[1, 2, 4, 8],
    heads=("pls",),
    scale_x=False,
    score_only=True,
)
candidate_scores = scores["candidate_scores"]
```

With `score_only=True`, `candidate_scores`, selected ids, `fold_ids`,
fit-cost counters, `n_pls_moment_candidates`, and scalar diagnostics stay
populated, while `oof_predictions`, `predictions`, `coefficients`, and
`intercept` are returned as empty `0 x 0` matrices.
