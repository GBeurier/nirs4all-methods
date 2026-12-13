# Generic estimator roles

A catalog ID identifies the numerical method. The estimator manifest describes
its available operations, accepted parameters, required inputs and fitted-state
format. Bindings use those declarations to fit, transform or predict against the
same native implementation. A direct C procedure can also appear in the catalog.

## Fit and reuse a model

1. Read the estimator manifest to choose a method and check its roles and input requirements.
   An input listed as optional can be required for some parameter values: the
   manifest's `required_when` entries (`n4m_method_input_condition_v1`) name
   the input, the parameter and the values that require it. For example,
   `preprocessing.orthogonalization.epo` requires `y` when `differences` is
   `regression` (its default) and not in `groups` mode.
   A parameter can apply to some choices of an enum only: its manifest entry
   carries `active_when` (`{"parameter", "values"}`). A value different from
   the default is refused when the controlling enum has another choice; the
   default is always accepted, so the resolved parameters returned by
   `n4m_estimator_get_params` recreate the estimator unchanged. For example,
   `selection.cars` accepts `top_k` only with `profile=native`.
2. Create the estimator with `n4m_estimator_create` and fit it with
   `n4m_estimator_fit`. Supply the required targets and fit only on training rows.
3. Apply a supported operation to new sample rows. A failed refit preserves the
   previous fitted state. Call `n4m_estimator_is_fitted` when the caller needs
   to distinguish fitted and unfitted handles.
4. For a stateful estimator, request its export size and write N4ME bytes into
   the caller's buffer. If the fitted state contains training rows, its export
   requires the explicit `N4M_EXPORT_ALLOW_TRAINING_ROWS` flag.

Use the method's own scientific page for its output convention, observed
comparison profiles and tolerances. The public header specifies the status,
ownership and shape contract of each operation.

OnPLS publishes calibration diagnostics through `n4m_estimator_fit_result`.
The block suffix is zero-based. `block_reconstruction_0` contains the centered
reconstruction of the first calibration block. `joint_scores_0` contains
that block's joint calibration scores. The fitted transform returns joint
scores for supplied rows. The N4ME state retains the fitted projection and
omits the calibration diagnostics.

[Estimator C header](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/estimator.h) ·
[Method index](../methods/index.md) · [Fitted-model wire serialization](../architecture/serialization.md)
