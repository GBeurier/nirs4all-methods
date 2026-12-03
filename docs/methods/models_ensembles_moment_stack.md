# `moment_stack` — n4m.ensemble.moment_stack

_Namespace_: **`n4m.ensemble`** · _Fully-qualified_: `n4m.ensemble.moment_stack` · _Catalog id_: `models.ensembles.moment_stack`

## API surface

**C ABI:** no standalone exported symbol is declared for this method.

**Python (verified public re-export):** `from n4m.ensemble import moment_stack`

**Signature:** [`moment_stack(X, y, **kwargs)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/_impl/native.py#L8926)

**R:** no current source-verified entry point was found for this catalog method.

**MATLAB / Octave:** no current source-verified entry point was found for this catalog method.

### Parameters

| Name | Type | Default |
|---|---|---|
| `X` | `—` | `required` |
| `y` | `—` | `required` |
| `kwargs` | `—` | `required` |

## Explanations

### Bibliographic source

No canonical paper defines this n4m moment-stack product route; its implementation is a documented linear stack over moment-compatible candidate predictions.

### Mathematical principle

Build a candidate prediction matrix from the declared moment-compatible routes and fit a linear meta-level combination using out-of-fold predictions, so the stack learns weights without reusing a candidate's own fit rows.

### Appropriate uses

Combining a fixed, auditable set of linear/moment-compatible spectral predictors when complementary errors are expected.

### Limits and validation

The stack requires a valid OOF plan and can overfit when many highly correlated candidates are included. It is a product composition rather than a claim of a new statistical estimator; assess it in an outer validation loop.

### Implementation

`n4m.ensemble.moment_stack` and `MomentStack`; no standalone C ABI symbol.

### Portable fixed Ridge and PLS recipe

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

### Sources and provenance

https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/ensemble.py; https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/_impl/moment_facade.py

## Catalog note

Python-backed train-only OOF linear stack over native moment-compatible Ridge, PLS sweep, PCR, continuum, ECR and CPPLS heads. Base predictions are fit on training folds only; the final reusable estimator fits the same base heads on all rows and applies a small Ridge meta-model over base predictions. This is a moment-model composition, not a nonlinear feature lift and not a fused CUDA grinder.

_Timing benchmark_: `benchmarks/cross_binding/bench_moment_stack_timing.py`


_See also_: [methods index](index.md).