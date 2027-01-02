# `inbred_parents` — n4m.utilities.genomic.inbred_parents

_Namespace_: **`n4m.utilities.genomic`** · _Fully-qualified_: `n4m.utilities.genomic.inbred_parents` · _Catalog id_: `utilities.genomic.inbred_parents`

## API surface

**C ABI:** no standalone exported symbol is declared for this method.

**Python (source-verified):** [`InbredParents()`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L10876).

```python
from n4m.roles import InbredParents

result = InbredParents().run(X, factors={"mother": mother, "father": father})
```

Use F1 calls in X and one label for each parent per cross.

**R (source-verified):** [`n4m_inbred_parents()`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L2372).

```r
library(n4m)
spec <- n4m_inbred_parents()
result <- n4m_run(spec, X, factors = list(mother = mother, father = father))
```

Use F1 calls in X and one label for each parent per cross.

**MATLAB / Octave (source-verified):** [`n4m.procedure(method_id, X, params, reference, Y, aux, outputFormat)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/procedure.m).

```matlab
addpath('bindings/matlab');
aux.factors.mother = mother;
aux.factors.father = father;
result = n4m.procedure('utilities.genomic.inbred_parents', X, struct(), [], [], aux);
```

Use F1 calls in X and one label for each parent per cross.

**JavaScript / WASM (source-verified):** [`InbredParents.run(...)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L11121).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const result = new n4m.InbredParents().run(X, undefined, { factors: { mother, father } });
```

Use matrices with rows, cols and a row-major Float64Array named data. Use F1 calls in X and one label for each parent per cross.

**Rust (source-verified):** [`n4m::roles::run_procedure`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/rust/n4m/src/roles.rs).

```rust
use n4m::Context;
use n4m::roles::{FitInputs, NamedInput, run_procedure};
let ctx = Context::new()?;
let id = "utilities.genomic.inbred_parents";
let labels = [
    NamedInput::factor("mother", &mother)?,
    NamedInput::factor("father", &father)?,
];
let inputs = FitInputs::new(x).named(&labels);
let result = run_procedure(&ctx, id, None, &inputs)?;
let doses = result.double_matrix("dose")?;
```

Use F1 calls in X and one label for each parent per cross. Use MatrixRef views and &str labels.

### Parameters

This operation has no declared tuning parameters.

## Explanations

### Bibliographic source

Python. [Cartesian product for exhaustive binary enumeration](https://docs.python.org/3/library/itertools.html#itertools.product).

### Mathematical principle

Homozygous offspring determine both parents. A heterozygous offspring requires opposite
alleles. Propagate both possible starting alleles through each connected group and
retain the solutions satisfying all crosses.
[Parental dose probabilities](utilities_genomic_parent_probabilities.md) also accept
heterozygous parents and calling errors.

At one locus let $b_i$ be zero or one. Each observed dose gives
$b_i+b_j=x_{ij}$. A unique solution returns $2b_i$ for parent $i$.
Two solutions give ambiguity. No solution gives a conflict.

### Appropriate uses

Recover the parental allele counts that can be determined from exact diploid single-cross calls.

Supply one F1 per row with mother and father labels from distinct inbred pools.
Use the same counted allele throughout each column. Leave missing observations empty
with NaN. Genotyping errors can invalidate a whole connected group of parents.

### Limits and validation

An exhaustive binary enumeration checks unique, contradictory and ambiguous calls.
Read the parents vector for output row order. Code 3 means unresolved. The ambiguous
and inconsistent masks distinguish the reasons. Do not feed code 3 to a marker model.

### Implementation

The native parents calculation uses the generic labelled role interface.

### Sources and provenance

https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/genomic/parents.cpp and https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/tests/test_breeding_roles.py

## Catalog note

Infer diploid parent calls from inbred single crosses and flag ambiguous or inconsistent components.


_See also_: [methods index](index.md).