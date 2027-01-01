# moments

Compute column sums and cross-products for linear models from rows of predictors and responses.

## ABI

- `n4m_lowlevel_moments_compute(ctx, X, Y, out_result)`
- `n4m_lowlevel_moments_subset_compute(ctx, X, Y, row_indices, n_indices, out_result)`
- `n4m_lowlevel_moments_subtract(ctx, lhs, rhs, out_result)`

All outputs are returned through `n4m_method_result_t`.

## Outputs

Double matrices:

- `x_sum` `(1, p)`, `y_sum` `(1, q)`
- `xtx` `(p, p)`, `xty` `(p, q)`, `yty` `(q, q)` raw moments
- `x_mean` `(1, p)`, `y_mean` `(1, q)`
- `cxx` `(p, p)`, `cxy` `(p, q)`, `cyy` `(q, q)` centered moments

Scalars:

- `n_samples`
- `n_features`
- `n_targets`

## Fold subtraction

The raw buffers are additive over rows. A train fold can therefore be computed
as:

1. `all = n4m_lowlevel_moments_compute(X, Y)`
2. `heldout = n4m_lowlevel_moments_subset_compute(X, Y, heldout_indices)`
3. `train = n4m_lowlevel_moments_subtract(all, heldout)`

`n4m_lowlevel_moments_subtract` subtracts only raw sums/products and then recomputes
`x_mean`, `y_mean`, `cxx`, `cxy` and `cyy` from the remaining row count. The result agrees with computing the training moments directly up to rounding.
Large offsets can cause cancellation. Subtract a common fixed offset before
computing either set of moments.

## Python

`n4m.lowlevel.moments` computes the moments of all rows or of some rows. It also
takes the held-out rows away from the moments of all rows:

```python
from n4m.lowlevel.moments import moments, moments_train_from_heldout

stats = moments(X, y)
subset = moments(X, y, row_indices=[0, 3, 5])
train = moments_train_from_heldout(X, y, heldout_indices=[1, 2, 8])
```

[`sweep_run`](sweep_run.md) compares Ridge and PLS candidates on these moments, and
the Ridge regressor fits one model:

```python
from n4m.estimators.regression.regularized import Ridge
from n4m.model_selection.sweep import sweep_run

screen = sweep_run(X, y, heads=("ridge",))
ridge_model = Ridge(alpha=0.1).fit(X, y)
y_hat = ridge_model.predict(X_test)
```

`CPPLS`, `ContinuumRegression` and `ECR` in `n4m.estimators.regression.latent` are
the other regressors of this family. They keep coefficients for the original
wavelengths and an intercept, and predict new spectra without a new screen.

For a broad search over linear preprocessing chains, use
`aom_moment_screen_refit_campaign(...)` of `n4m.model_selection.aom_campaign`. It
ranks the chains on moments, then refits the best ones with exact
cross-validation. The same module has the regressors that do this and keep the
winner for prediction on new spectra:

- `AOMMomentScreenRefitRegressor`
- `AOMMomentPLSScreenRefitRegressor`
- `AOMMomentPLSExactScreenRefitRegressor`
- `AOMMomentRidgeScreenRefitRegressor`

`n4m.model_selection.aom_search` has the helpers for the reports of a search. To
use a winner again:

- `aom_screen_refit_candidate_pool(report)`
- `aom_refit_execution_plan(report)`
- `aom_refit_candidates(X, y, rows, ...)`
- `aom_chain_fixed_fit_run(X, y, chain, ...)`
- `AOMFixedCandidateRegressor.from_refit_report(report)`

To read and store a report:

- `build_aom_strict_chain_grid(...)`
- `decode_aom_chains(report)`
- `aom_candidate_table(report)`
- `aom_evaluate_candidates(X_train, y_train, X_eval, y_eval, rows, ...)`
- `aom_candidate_operator_summary(report_or_rows)`
- `aom_candidate_route_summary(report_or_rows)`
- `aom_candidate_rank_diagnostics(report_or_rows)`
- `aom_candidate_report_records(report_or_rows)`
- `aom_save_candidate_report(path, report_or_rows)`
- `aom_load_candidate_report(path)`

`aom_evaluate_candidates` refits the candidates on your training rows and compares
their rank in cross-validation with their rank on the evaluation rows.
`aom_candidate_route_summary` tells how each candidate was computed. A saved report
keeps the decoded chains, so you can compare it later or fit its winner again.

## Backend

The default build accumulates in F64 on CPU. In CUDA-enabled builds the Gram
products (`X'X`, `X'Y`, `Y'Y`) use the existing compile-time `linalg` dispatch
to cuBLAS.
