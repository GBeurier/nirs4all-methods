# `ragged_summary` — n4m.utilities.ragged_summary

_Namespace_: **`n4m.utilities`** · _Fully-qualified_: `n4m.utilities.ragged_summary` · _Catalog id_: `utilities.ragged_summary`

## API surface

**C ABI:** no standalone exported symbol is declared for this method.

**Python (verified public re-export):** `from n4m.roles import RaggedSummary`

**Signature:** [`RaggedSummary(*, offsets = None, presence = (), time_coordinates = (), missing_policy = 'reject', statistics = (), include_length = True, include_duration = True, include_presence = True, min_observations = 1, channel_bounds = ())`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L8957)

### Generated generic procedure bindings

The legacy API scanner above excludes generated role bindings. This procedure is available through the following native transports; their coverage is tracked separately in [generic role coverage](../parity/estimator_roles_coverage.md).

- **Python:** `from n4m.roles import RaggedSummary`; `RaggedSummary(offsets=...).run(packed)["features"]` ([generated source](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py)).
- **R:** `n4m::n4m_ragged_summary(offsets=...)`, then `n4m::n4m_run(object, packed)$features` ([generated source](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R)).
- **JS/WASM:** `new RaggedSummary({offsets: [...]})`, then `object.run(packed).features` ([generated source](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts)).
- **C ABI / Rust:** generic `n4m_procedure_run` in [`estimator.h`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/estimator.h); Rust uses `Procedure::run`.

### Parameters

| Name | Type | Default |
|---|---|---|
| `offsets` | `—` | `None` |
| `presence` | `—` | `()` |
| `time_coordinates` | `—` | `()` |
| `missing_policy` | `—` | `'reject'` |
| `statistics` | `—` | `()` |
| `include_length` | `—` | `True` |
| `include_duration` | `—` | `True` |
| `include_presence` | `—` | `True` |
| `min_observations` | `—` | `1` |
| `channel_bounds` | `—` | `()` |

## Explanations

### Bibliographic source

Descriptive population statistics and explicit temporal support. This operator is specified by its native sequence contract rather than a separate learned model. NumPy documents the same population-standard-deviation convention (ddof=0): https://numpy.org/doc/stable/reference/generated/numpy.std.html.

### Mathematical principle

For each observed sequence and channel, emit the arithmetic mean, population standard deviation (ddof=0), minimum and maximum. Append the sequence length, last-minus-first physical time (or index span when times are absent), and presence indicator one. Explicitly absent sequences receive zeros and indicator zero only under the opt-in zero_with_indicator policy; the default reject policy refuses absence.

### Appropriate uses

Creating a fixed-width tabular view of variable-duration, multichannel records before fold-scoped predictive fitting, while retaining source presence evidence.

### Limits and validation

Summaries discard detailed temporal ordering and cannot replace a sequence model. No resampling, padding or learned imputation occurs. Offsets must be integral and bound the packed rows; present sequences must be nonempty, absent sequences empty, and optional finite times strictly increasing per sequence. The shared procedure input contract requires at least one observed packed row. Nonfinite output is refused.

### Implementation

The native utilities.ragged_summary procedure uses the existing n4m_procedure_run ABI. cpp/src/core/estimator/procedures.cpp accumulates means and squared deviations by Welford updates in double on each channel prescaled by an exact power of two, so no intermediate overflows for finite input on any platform, and checks the resulting double features. Python/R/JS/Rust bindings marshal typed parameters and matrices without recomputing statistics. Independent NumPy population reductions and malformed-boundary cases qualify it.

### Sources and provenance

https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/estimator.h; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/estimator/procedures.cpp; https://github.com/GBeurier/nirs4all-methods/blob/main/catalog/methods/utilities.ragged_summary.yaml; https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/tests/test_ragged_summary.py

## Qualification

The primary reference uses NumPy per-series population moments and endpoint durations (composed stock primitives).

The series [2,4] at times [1,4] gives mean 3, population SD 1, extrema 2 and 4, length 2 and duration 3. An absent series emits zeros and a zero presence flag.

Exact discrete results and the declared floating-point budget.
`bindings/python/tests/test_s17b_analytic_witnesses.py:test_two_point_series_and_explicit_absence`

## Catalog note

Packed ragged series summary: per-channel mean/population std/min/max, length, duration and presence. Default refuses absence; explicit zero_with_indicator emits zeros for absent sequences. No resampling or learned imputation.


_See also_: [methods index](index.md).