# AOM calibration

The first four regressors below belong to `n4m.model_selection`. The linear
ridge stack belongs to `n4m.ensemble`.

## Choosing a calibration

| Regressor | How the model is selected |
|---|---|
| AOMPLSRegressor | Compare all branches, chains and SIMPLS component counts by cross-validation. Refit the winner. |
| AOMRidgeRegressor | Compare all branches, chains and penalties. One eigendecomposition per fold and view serves all penalties. |
| FastAOMPLSRegressor | Screen candidates by covariance within each training fold. Validate the leading candidate and repeat the screen on all calibration rows. |
| FastAOMRidgeRegressor | Apply the same screening procedure to ridge regression. |
| LinearRidgeStackRegressor | Tune each base model inside each training fold. Fit ridge regression to the out-of-fold predictions. |

The `strict10-gaussian-density-v2` bank is identity; SG smooth (11,2)/(21,3);
SG first derivative (11,2)/(21,3); SG second derivative (11,2); detrend degree
1/2; and Gaussian sigma 1/2. Widths are channel counts. SG uses unit spacing
and zero padding. Gaussian kernels are sampled densities
`exp(-x*x/(2*sigma*sigma))/(sigma*sqrt(2*pi))`, truncated at four sigmas, with
zero padding. In the first and last half-window, smoothing changes the level
and a derivative can retain a constant offset. Remove offsets before filtering
or exclude the affected channels after filtering.
The generic Gaussian operator uses discrete sum normalization by default.
For this operator, descriptor mode 0 is unnormalized, 1 is discrete-normalized,
and 2 is density-normalized. The versioned bank passes `(sigma, 4, 2)`.

The optional `lvse` bank extension adds fold-local fitted terminals to each
fixed chain. See [spectral encoding](spectral_encoding.md) for parameters,
rank reuse, affine exports and the distinction from non-affine GCU/SNV.
An AOM LVSE window must contain at least two channels. A representation with
a numerical SVD failure is invalidated for that CV fold; other candidates
remain eligible. PLS also retries smaller component counts after a numerical
failure at the requested maximum, including for chains without LVSE.

The chain grammar allows each of three roles (smoother, derivative, detrend)
at most once, in every order, with identity a separate singleton. Cumulative
counts are 10/62/206 at depth 1/2/3. Ties follow `(length, signature)` order.
Default branches are raw/SNV/MSC; SNV uses population standard deviation
(`ddof=0`), MSC uses a training-only reference. Centering is fitted per fold.
The default split uses three contiguous folds. If rows are sorted by response,
supply `fold_ids` or shuffle independent samples before fitting. PLS tests prefixes 1..25 (unavailable prefixes get infinite
error). Default Ridge grids have 50 log-spaced factors 1e-6..1e6 multiplied by
`trace(Xc @ Xc.T)/n` from raw calibration X. Explicit alphas are absolute.
Scores are the mean of fold RMSEs, not pooled validation RMSE.

Fast screening uses exact covariance numerators and leading-rank covariance
energy denominators (`rank=200` by default). The native implementation computes
the leading exact Gram-SVD factors, not a randomized SVD. Scores with truncated
denominators can exceed one. All screening costs belong in measured fit time.
Only the strict-linear operator is folded. SNV/MSC branches still run at
prediction; a raw-input affine export cannot represent these branches.

## Fully linear Ridge stack

```python
from n4m.ensemble import LinearRidgeStackRegressor

stack = LinearRidgeStackRegressor(cv=3, inner_cv=3).fit(X_train, y_train)
prediction = stack.predict(X_test)  # already compressed
model = stack.export_affine()       # independent coefficients and intercept only
prediction = model.predict(X_test)
print(model.numeric_bytes)
```

For base coefficients B (p by m), base intercepts b, meta weights w and meta
intercept bm, the export is beta = B w and intercept = b w + bm. It preserves
the trained stack's predictions, including all intercepts. `compress_linear_stack`
also supports multiple output columns and can compress an existing affine stack
without retraining. Fixed affine preprocessing must already be in the base
coefficients. Nonlinear/sample-adaptive transforms cannot be folded into raw X.

Base tuning inside each outer OOF fold only sees that fold's training rows.
The base grids are recomputed on those rows. The meta grid uses OOF design
energy. Meta CV is a tuning criterion, not an unbiased generalization estimate;
report accuracy on an untouched external test set. Compression reduces
inference and deployment storage, while the complete OOF/base/meta training
still has to run. `predict_uncompressed` is retained for auditing. The exported
`AffinePredictor` contains no base models, OOF predictions or training data.

## Related calibrations

[AOM-PLS](aom_pls.md) selects one of nine operators and up to 15 components
by default. [Global Ridge](aom_ridge_global.md) uses four penalties and
five folds. Both use a single linear transformation of the spectra.
The [chain selector](aom_chain_ridge_pls.md) fits PLS on an augmented
matrix with `policy="grid"` and applies ridge to the PLS scores with
`policy="single"`. The two penalties have different meanings.

## Estimator fit result

The generic estimator role (`aom_pop.calibration`, read with
`n4m_estimator_fit_result` or `fitResult()` in JavaScript) reports the
internal selection together with every screened candidate:

- `branches`: the requested branch kinds (0 raw, 1 SNV, 2 MSC), in row order.
- `chain_offsets`: chain `c` holds operators `chain_offsets[c]` up to
  `chain_offsets[c + 1]` of `operator_kinds` (`N4M_OP_*`), whose parameters
  are `operator_params[operator_param_offsets[i]]` up to
  `operator_params[operator_param_offsets[i + 1]]`. The chains are the
  `strict10-gaussian-density-v2` chain universe for `max_depth`, in signature
  order (10, 62 or 206 chains).
- `cv_scores`: mean-fold validation RMSE. Rows are the (branch, chain) pairs,
  branch-major; columns are the components 1 to `max_components` (PLS head) or
  the absolute `alphas` (Ridge head, also reported). Fast mode keeps only the
  curve of the chain screened in each fold (one row).
- `screen_scores` (Fast mode only): the covariance screening criterion of every
  (branch, chain) pair on the full training data, one column, branch-major;
  higher is better and the maximum is the selected pair. NaN marks a chain that
  failed numerically. It is a screening criterion, not an RMSE.
- `selected_branch`, `selected_chain_index`, `selected_parameter_index`, and
  `selected_n_components` (PLS) or `selected_alpha` (Ridge).

`aom_pop.aom_pls` reports `operator_scores` (best validation RMSE per bank
operator), `rmse_curves` (operators x components) and the bank it screened
(`operator_kinds`, `operator_param_offsets`, `operator_params`);
`aom_pop.pop_pls` reports `component_scores` (components x operators),
`prefix_scores` and the same bank. All these scores come from the internal
cross-validation of the training data passed to `fit`. They describe the
internal selection and are not outer out-of-fold or test scores.

The linear Ridge stack pools validation residuals across all folds to
select base and meta penalties. Branch calibration gives each fold RMSE
the same weight. These criteria can select different penalties.
