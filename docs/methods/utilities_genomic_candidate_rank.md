# `candidate_rank` — n4m.utilities.genomic.candidate_rank

_Namespace_: **`n4m.utilities.genomic`** · _Fully-qualified_: `n4m.utilities.genomic.candidate_rank` · _Catalog id_: `utilities.genomic.candidate_rank`

## API surface

**C ABI:** no standalone exported symbol is declared for this method.

**Python (source-verified):** [`CandidateRank(*, cutoff=0)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L10673).

```python
from n4m.roles import CandidateRank

result = CandidateRank().run(X, factors={"id": id})
```

Use a column of predicted values in X and one unique label per candidate.

**R (source-verified):** [`n4m_candidate_rank(cutoff = 0L)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L2331).

```r
library(n4m)
spec <- n4m_candidate_rank()
result <- n4m_run(spec, X, factors = list(id = id))
```

Use a column of predicted values in X and one unique label per candidate.

**MATLAB / Octave (source-verified):** [`n4m.procedure(method_id, X, params, reference, Y, aux, outputFormat)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/procedure.m).

```matlab
addpath('bindings/matlab');
aux.factors.id = id;
result = n4m.procedure('utilities.genomic.candidate_rank', X, struct(), [], [], aux);
```

Use a column of predicted values in X and one unique label per candidate.

**JavaScript / WASM (source-verified):** [`CandidateRank.run(...)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L10949).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const result = new n4m.CandidateRank().run(X, undefined, { factors: { id } });
```

Use matrices with rows, cols and a row-major Float64Array named data. Use a column of predicted values in X and one unique label per candidate.

**Rust (source-verified):** [`n4m::roles::run_procedure`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/rust/n4m/src/roles.rs).

```rust
use n4m::Context;
use n4m::roles::{FitInputs, NamedInput, run_procedure};
let ctx = Context::new()?;
let id = "utilities.genomic.candidate_rank";
let labels = [
    NamedInput::factor("id", &id)?,
];
let inputs = FitInputs::new(x).named(&labels);
let result = run_procedure(&ctx, id, None, &inputs)?;
let ranks = result.int64_vector("rank")?;
```

Use a column of predicted values in X and one unique label per candidate. Use MatrixRef views and &str labels.

### Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `cutoff` | `int` | `0` | Largest retained rank in each group. Zero keeps every candidate. Minimum `0`. |

## Explanations

### Bibliographic source

SciPy. [Rank data with the minimum convention](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.rankdata.html).

### Mathematical principle

Sort within each group by descending score and then ascending identifier. Exact
ties share the smallest rank. The rank vector follows input order. The order vector
contains zero-based selected row indices and selected lists their identifiers.

For score $s_i$ in group $g_i$ the competition rank is
$1+\sum_{j:g_j=g_i} [s_j>s_i]$. Scores 9, 9 and 7 therefore rank 1, 1 and 3.

### Appropriate uses

Select the highest predicted values in each group while keeping everyone tied at the cutoff.

Use a single finite score column and a unique id label per candidate. An optional
group factor separates selection pools. Scores must already have the desired direction.

### Limits and validation

Grouped cases match minimum ranks from SciPy on negated scores. A cutoff of one can
retain several candidates. Identifiers are compared as text in UTF-8 byte order.

### Implementation

The native rank calculation uses the generic labelled role interface.

### Sources and provenance

https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/genomic/rank.cpp and https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/tests/test_breeding_roles.py

## Catalog note

Rank candidates within groups and keep all ties at a cutoff.


_See also_: [methods index](index.md).