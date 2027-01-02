# `ragged_summary` — n4m.utilities.ragged_summary

_Namespace_: **`n4m.utilities`** · _Fully-qualified_: `n4m.utilities.ragged_summary` · _Catalog id_: `utilities.ragged_summary`

## API surface

**C ABI:** no standalone exported symbol is declared for this method.

**Python (source-verified):** [`RaggedSummary(*, offsets=None, presence=(), time_coordinates=(), missing_policy='reject', statistics=(), include_length=True, include_duration=True, include_presence=True, min_observations=1, channel_bounds=())`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L10470).

```python
from n4m.roles import RaggedSummary

result = RaggedSummary(offsets=offsets).run(values)
```

Pack the measurements of all samples into one column. The offsets go from zero to its row count.

**R (source-verified):** [`n4m_ragged_summary(offsets = NULL, presence = c(), time_coordinates = c(), missing_policy = "reject", statistics = c(), include_length = TRUE, include_duration = TRUE, include_presence = TRUE, min_observations = 1L, channel_bounds = c())`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L2289).

```r
library(n4m)
spec <- n4m_ragged_summary(offsets = offsets)
result <- n4m_run(spec, values)
```

Supply packed values and zero-based offsets including the final length.

**MATLAB / Octave (source-verified):** [`n4m.procedure(method_id, X, params, reference, Y, aux, outputFormat)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/procedure.m).

```matlab
addpath('bindings/matlab');
params = struct('offsets', offsets);
result = n4m.procedure('utilities.ragged_summary', values, params);
```

Supply packed values and zero-based offsets including the final length.

**JavaScript / WASM (source-verified):** [`RaggedSummary.run(values)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L10697).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const result = new n4m.RaggedSummary({ offsets }).run(values);
```

Use matrices with rows, cols and a row-major Float64Array named data. Pack the measurements of all samples into one column. The offsets go from zero to its row count.

**Rust (source-verified):** [`n4m::roles::run_procedure`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/rust/n4m/src/roles.rs).

```rust
use n4m::Context;
use n4m::roles::{FitInputs, Params, run_procedure};

let ctx = Context::new()?;
let id = "utilities.ragged_summary";
let inputs = FitInputs::new(x);
let mut params = Params::new(&ctx, id)?;
params.set_int_array("offsets", &offsets)?;
let result = run_procedure(&ctx, id, Some(&params), &inputs)?;
let features = result.double_matrix("features")?;
```

Represent matrices with n4m::MatrixRef. Pack observations into x. Supply zero-based sample offsets ending at the row count.

### Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `offsets` | `int_array` (required) | `—` | Boundaries separating the observations belonging to successive groups. Minimum `0`. |
| `presence` | `int_array` | `[]` | Mask identifying observations eligible for each ragged group summary. Minimum `0`. Maximum `1`. |
| `time_coordinates` | `double_array` | `[]` | Acquisition coordinates used for time-dependent group summaries. |
| `missing_policy` | `enum` | `"reject"` | Choose how missing values enter or are excluded from the group statistics. Values are `reject`, `zero_with_indicator`. |
| `statistics` | `int_array` | `[]` | Ordered subset of mean (0), population standard deviation (1), minimum (2) and maximum (3). Empty selects all four. |
| `include_length` | `bool` | `true` | Append the observation count after all channels. |
| `include_duration` | `bool` | `true` | Append elapsed time or the index span. |
| `include_presence` | `bool` | `true` | Append the indicator to the feature matrix. The result always includes the presence vector. |
| `min_observations` | `int` | `1` | Minimum positive observation count per present sequence. Minimum `1`. |
| `channel_bounds` | `double_array` | `[]` | Inclusive lower and upper pairs in channel order, applied only to present rows. |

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