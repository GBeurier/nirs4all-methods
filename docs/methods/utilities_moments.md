# `moments` — n4m.lowlevel.moments.moments

_Namespace_: **`n4m.lowlevel.moments`** · _Fully-qualified_: `n4m.lowlevel.moments.moments` · _Catalog id_: `utilities.moments`

## API surface

**C ABI (ABI 2):** [`n4m_lowlevel_moments_compute`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/lowlevel.h#L13) · [`n4m_lowlevel_moments_subset_compute`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/lowlevel.h#L13) · [`n4m_lowlevel_moments_subtract`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/lowlevel.h#L14). Use the linked public header for the exact signature, configuration, and result handles.

**Python (verified public re-export):** `from n4m.lowlevel.moments import moments`

**Signature:** [`moments(X, y, *, row_indices = None)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/_impl/native.py#L775)

**R** · [Usage example](https://methods.nirs4all.org/methods/utilities_moments.html#panel-r) · [Binding source](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L2113)

**MATLAB / Octave** · [Usage example](https://methods.nirs4all.org/methods/utilities_moments.html#panel-matlab) · [Binding source](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/procedure.m)

### Parameters

| Name | Type | Default |
|---|---|---|
| `X` | `—` | `required` |
| `y` | `—` | `required` |
| `row_indices` | `—` | `None` |

## Explanations

### Bibliographic source

No single canonical paper defines the ABI utility surface; it implements standard first- and second-moment sufficient statistics used by linear-model updates.

### Mathematical principle

Accumulate quantities such as sample count, feature sums, cross-products, and response cross-products so compatible linear fits can be computed or updated without retaining every original row.

### Appropriate uses

Auditable aggregation and replay of moment-compatible linear calibration calculations.

### Limits and validation

Moments do not retain row identities, nonlinear transformations, or arbitrary fold structure. Merging statistics is only valid for identically defined feature spaces and preprocessing; it cannot recover information discarded upstream.

### Implementation

`n4m.lowlevel.moments`; C ABI symbols in the `n4m_lowlevel_moments_*` family.

### Sources and provenance

https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/lowlevel/moments.py; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/lowlevel.h

## Qualification

The primary reference uses NumPy raw and centered cross-products (composed stock primitives).

Centered XX, XY and YY subtract the respective outer products of column sums divided by sample count. Raw moments add over disjoint subsets.

Exact discrete results and the declared floating-point budget.
`bindings/python/tests/test_s17b_analytic_witnesses.py:test_centered_moments_follow_raw_moments_and_raw_moments_are_additive`

## Catalog note

Row-additive sufficient-statistics substrate returning raw and centered X'X, X'Y and Y'Y moments. Fold subtraction is exact for train-from-heldout moment screens.

_Timing benchmark_: `benchmarks/cross_binding/bench_moment_sweep_timing.py`


_See also_: [methods index](index.md).