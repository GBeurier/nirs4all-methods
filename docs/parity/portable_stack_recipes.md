# Portable fixed stacking recipes

The 4–6 December 2026 study of Methods 1.6.0 examined fixed stacks and
fold assignments. These profiles use the public n4m roles for fixed recipes. The method pages describe [Linear Ridge Stack](../methods/aom_pop_linear_ridge_stack.md) and [Moment Stack](../methods/models_ensembles_moment_stack.md).

## Fixed-view Ridge recipe

The [fixed-role recipe and conformance fixture](../../parity/fixtures/linear_ridge_stack_fixed_roles_v1.json)
records identity and zero-padded first-difference views in base-column order.
Both native `aom_pop.aom_chain_sweep` base steps use the same explicit four
calibration folds and a singleton alpha grid of 0.25. Singleton strengths
fix the choice that nested CV would otherwise make. Fit
`models.regularized.ridge` at alpha 0.01 on the two native OOF columns and
calibration targets, with centering and without feature scaling. Predict on
the two query columns from the separately full-calibration fitted bases.

The [fixed Ridge and PLS recipe](#fixed-ridge-and-pls-recipe)
describes the same sample alignment and native fit/held-out prediction
transport. For this fixed two-view Ridge recipe, the Python wrapper's
compressed prediction agrees with the staged fitted predictors. Multi-value
grids require the wrapper's nested base tuning inside each outer training
fold. The fixed-view recipe does not qualify that selection mode.

## Fixed Ridge and PLS recipe

The [fixed-role recipe and conformance fixture](../../parity/fixtures/moment_stack_fixed_roles_v1.json)
records the ordered base steps, meta model, four explicit folds and independent
scikit-learn outputs. This profile covers one regression target with one fixed
identity-chain Ridge basis and one fixed identity-chain one-component PLS
basis. Center X and y and keep the original scales. The fixed strengths are
0.25 for the Ridge basis and 0.01 for the meta Ridge.

1. Fit each `aom_pop.aom_chain_sweep` base with the same calibration rows,
   targets and declared fold IDs. Each native sweep has a singleton grid and
   produces one OOF column plus a full-calibration fitted predictor.
2. Check both returned `fold_ids` arrays against the supplied partition and
   join both `oof_predictions` columns in the original calibration sample
   order. With external tables, align by stable sample and target IDs before
   constructing the matrices. Fit `models.regularized.ridge` on those OOF
   columns and calibration y in that same order.
3. For each query, predict from the two full-calibration bases, assemble the
   columns in recipe order, and predict from the fitted meta Ridge. Query
   labels do not enter any step.

The fixture uses the public native role routes in Python, R, JS/WASM and Rust
(linked and dynamic). In Octave, `n4m.fit_diagnostics` accepts the declared folds
as `aux.fold_ids` and returns diagnostics and query predictions from the same
native fit. This fixed profile uses the native sweep's existing fold
execution. Broader Python portfolio configurations, including inner
selection among multiple PLS component counts, require their own fit
profiles.

## SDK recipe qualification

The Moment Stack recipe combines fitted base predictors in the host.
An individual Ridge fit or PLS sweep checks only one part of that workflow.
The following comparisons distinguish the assembled out-of-fold columns
from predictions on held-out rows.

| Scope | Role | Recorded step | Output and partition | Control |
| --- | --- | --- | --- | --- |
| `fixed-moment-stack-oof-v1` | Fold-local out-of-fold base columns | `n4m.ensemble.MomentStack`, `base_oof` | `oof_base_predictions`, `fit` | Independent NumPy reconstruction |
| `fixed-moment-stack-heldout-v1` | Held-out stacked predictions | `n4m.ensemble.MomentStack`, `heldout_predict` | `heldout_response_values`, `evaluate` | Independent NumPy reconstruction |
| `default-single-response-sdk-v1` | Default six-head stack, one response | `NativeMomentStackRegressor` | `oof_prediction`, `fit`; `heldout_prediction`, `evaluate` | Standalone Methods estimator |
| `default-joint-response-sdk-v1` | Default six-head stack, two responses | `NativeMomentStackRegressor` | `oof_prediction`, `fit`; `heldout_prediction`, `evaluate` | Standalone Methods estimator |

The two fixed-role scopes run on the
[fixed-role fixture](../../parity/fixtures/moment_stack_fixed_roles_v1.json), which the archives identify by its SHA-256
digest. The standalone Methods estimator is a conformance control, not an independent reference.

The R, WASM, GNU Octave and both Rust routes run the same archived calibration and evaluation inputs through DAG-ML.
The fixed scopes preserve the explicit fold IDs. Each default scope repeats the SDK's outer KFold validation and
full-calibration refit. Inside each fit, the stack builds the base OOF columns from its own calibration folds. The PLS
component selection uses ordered inner folds and the meta Ridge fits on the assembled OOF columns.

The host run archives include the executed fold schedules, sample and response identities, and predicted
values. Each host repeats the execution from the sealed archive. The matrix computes the numerical differences from
both stored operands, using the tolerance of the original scenario. A missing measurement remains a pending cell.

The same qualification runner handles the tall and wide identity-view Linear Ridge Stack scenarios. It preserves the
archived Ridge candidate grid and places each outer validation block outside its corresponding training rows during
base selection. The portable C++ workflow supplies its reference.

See `benchmarks/cross_binding/sdk_recipes.py` for the recipe declaration.
