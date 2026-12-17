# `linear_ridge_grid` — n4m.ensemble.linear_ridge_grid

_Namespace_: **`n4m.ensemble`** · _Fully-qualified_: `n4m.ensemble.linear_ridge_grid` · _Catalog id_: `aom_pop.linear_ridge_grid`

## API surface

**C ABI:** no standalone exported symbol is declared for this method.

**Python (verified public re-export):** `from n4m.roles import LinearRidgeGrid`

**Signature:** [`LinearRidgeGrid()`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L831)

**R** · [Usage example](https://methods.nirs4all.org/methods/aom_pop_linear_ridge_grid.html#panel-r) · [Binding source](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L619)

**MATLAB / Octave** · [Usage example](https://methods.nirs4all.org/methods/aom_pop_linear_ridge_grid.html#panel-matlab) · [Binding source](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/procedure.m)

## Explanations

### Bibliographic source

Original Methods Linear Ridge Stack penalty grid. https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/_impl/linear_ridge_stack.py

### Mathematical principle

Sum the population variances of the raw training columns, floor the trace at `1e-12`, and multiply by 50 logarithmically spaced values from `1e-6` to `1e6`.

### Appropriate uses

Construct a fold-local grid for the prescribed raw or out-of-fold training rows.

### Limits and validation

The caller supplies the training partition. The grid depends on the units and scales of its features, and the procedure refuses nonfinite input.

### Implementation

Generic role `aom_pop.linear_ridge_grid` through `n4m_procedure_run` and the public procedure bindings.

### Sources and provenance

https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/aom_calibration.cpp; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/estimator/procedures.cpp

## Qualification

The primary reference uses NumPy population variance and logspace (composed stock primitives).

## Catalog note

Fit-scope preparation on raw feature rows or aligned meta OOF rows, with O(p) workspace. Caller declares the training cohort.


_See also_: [methods index](index.md).