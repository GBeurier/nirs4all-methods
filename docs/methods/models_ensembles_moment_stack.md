# `moment_stack` — n4m.ensemble.moment_stack

_Namespace_: **`n4m.ensemble`** · _Fully-qualified_: `n4m.ensemble.moment_stack` · _Catalog id_: `models.ensembles.moment_stack`

## API surface

**C ABI:** no standalone exported symbol is declared for this method.

**Python (source-verified):** [`moment_stack(X, y, **kwargs)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/_impl/native.py#L8915).

```python
from n4m.ensemble import moment_stack

model = moment_stack(X_train, y_train)
predictions = model.predict(X_new)
```

Pair calibration spectra with measured responses. Keep the same columns for new samples.

### Parameters

This table gives the parameters of the Python function `moment_stack`.

| Name | Type | Default |
|------|------|---------|
| `X` | `—` | `required` |
| `y` | `—` | `required` |
| `**kwargs` | `—` | `—` |

## Explanations

### Bibliographic source

No canonical paper defines this n4m moment-stack product route; its implementation is a documented linear stack over moment-compatible candidate predictions.

### Mathematical principle

Build a candidate prediction matrix from the declared moment-compatible routes and fit a linear meta-level combination using out-of-fold predictions, so the stack learns weights without reusing a candidate's own fit rows.

### Appropriate uses

Combining a fixed, auditable set of linear/moment-compatible spectral predictors when complementary errors are expected.

### Limits and validation

The stack requires a valid OOF plan and can overfit when many highly correlated candidates are included. It is a product composition rather than a claim of a new statistical estimator; assess it in an outer validation loop. See the [portable fixed Ridge and PLS recipe](../parity/portable_stack_recipes.md#fixed-ridge-and-pls-recipe) for the qualified fixed profile and its host routes. MomentStack runs as an SDK recipe, not as one native operation, so it has no canonical C++ reference. Each of its scopes is qualified on its own against a control: the [SDK recipe qualification](../parity/portable_stack_recipes.md#sdk-recipe-qualification) lists them.

### Implementation

`n4m.ensemble.moment_stack` and `MomentStack`: an SDK recipe over owner Ridge and PLS sweep calls; no standalone C ABI symbol.

### Sources and provenance

https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/ensemble.py; https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/_impl/moment_facade.py

## Catalog note

Train-only out-of-fold linear stack over native moment-compatible Ridge, PLS sweep, PCR, continuum, ECR and CPPLS heads. The final reusable estimator refits the same heads on all training rows and applies a Ridge meta-model to their predictions. Python convenience estimator. The portable recipe uses DAG-ML stacking of registered roles. AOMChainSweep consumes training-scope fold_ids. Held-out base predictions form the OOF matrix for a Ridge meta-model. Eligible affine bases support a single coefficient vector through export_affine.

_Timing benchmark_: `benchmarks/cross_binding/bench_moment_stack_timing.py`


_See also_: [methods index](index.md).