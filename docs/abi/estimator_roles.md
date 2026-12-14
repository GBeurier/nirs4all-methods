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

## Presets

A method option names a convention: an algorithm variant, a numerical rule or
a scope rule. A catalog preset names a published package that uses a
combination of such conventions. The catalog `estimator.presets` list declares
each preset with its `id`, its `reference` (package, version and function), its
`fixed` values (conventions the package hard-codes) and its `defaults` (package
argument defaults a caller may override). A method with presets gains a
generated enum parameter `preset`, with choices `none` (the default) and the
preset ids. The manifest JSON publishes every method's `"presets"` array, which
is empty for a method without presets:
`{"id", "reference", "fixed": {name: value}, "defaults": {name: value}}`.

The core resolves each parameter in this order:

1. an explicit value that differs from the catalog default;
2. otherwise the value the selected preset assigns;
3. otherwise the explicit value or the catalog default.

An explicit value equal to the catalog default therefore counts as unset under
a preset. The generated Python and R classes send every parameter, defaults
included, so this rule lets a preset apply through them. To run a
package-defined procedure with an option at its catalog default, pass
`preset="none"` with explicit options.

Validation refuses an explicit value that contradicts a fixed preset value
(`parameter 'clip' is fixed to unit_interval by preset='plantcv'`). It accepts
an explicit value equal to the fixed value. A preset value is inert when the
caller's other choices make its parameter inactive (`active_when`), and the
same value sent back explicitly is also accepted. N4ME writes the resolved
values, so a preset's values appear explicitly in the payload, and
`n4m_estimator_get_params` returns them for a new create. Both round trips
reproduce the estimator. For example,
`preprocessing.signal_conversion.reflectance_from_references` with
`preset="plantcv"` resolves `clip="unit_interval"`.

Use the method's own scientific page for its output convention, observed
comparison profiles and tolerances. The public header specifies the status,
ownership and shape contract of each operation.

OnPLS publishes calibration diagnostics through `n4m_estimator_fit_result`.
The block suffix is zero-based. `block_reconstruction_0` contains the centered
reconstruction of the first calibration block. `joint_scores_0` contains
that block's joint calibration scores. The fitted transform returns joint
scores for supplied rows. The N4ME state retains the fitted projection and
omits the calibration diagnostics.

## Target-domain alignment

Each method in the JSON manifest declares `target_domain_alignment`. An empty
array means that the method takes no target-domain input. Otherwise read the
unconditional rule or the rule whose `parameter` has a value in `values`.
For example, `utilities.transfer_metrics` requires paired rows when `paired`
is true. Python calls the target-domain input `X_target`.

| Alignment | Meaning |
| --- | --- |
| `paired_rows` | Row i of `X_target` measures the same sample as row i of X. |
| `independent_rows` | The rows can differ. The two matrices share columns. |
| `reference_rows` | Fit on `X_target` and evaluate the queries in X. |
| `single_row` | Supply one reference spectrum of shape 1 × p. |
| `presence_mask` | Supply a 0/1 matrix with the shape of X. |

Consult `required_when` to decide whether to supply an optional input for a
specific parameter choice. Alignment describes how the rows relate when that
input is present. `axis_unit_required` is `"nm"` for augmenters requiring
wavelengths in nanometres and `null` otherwise. Supply finite, strictly
increasing wavelengths in the declared unit. The library does no conversion.

[Estimator C header](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/estimator.h) ·
[Method index](../methods/index.md) · [Fitted-model wire serialization](../architecture/serialization.md)
