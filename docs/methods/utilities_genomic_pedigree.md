# `pedigree` — n4m.utilities.genomic.pedigree

_Namespace_: **`n4m.utilities.genomic`** · _Fully-qualified_: `n4m.utilities.genomic.pedigree` · _Catalog id_: `utilities.genomic.pedigree`

## API surface

**C ABI:** no standalone exported symbol is declared for this method.

**Python (source-verified):** [`Pedigree(*, inbreeding=0, selfing=0, groups=0, maternal_grandsire=False, relationship=True, inverse=False)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L10908).

```python
from n4m.roles import Pedigree

result = Pedigree().run(factors={"id": id, "mother": mother, "father": father})
```

Use one label per individual, in any order. Write 0 for an unknown parent.

**R (source-verified):** [`n4m_pedigree(inbreeding = 0.0, selfing = 0.0, groups = 0L, maternal_grandsire = FALSE, relationship = TRUE, inverse = FALSE)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L2390).

```r
library(n4m)
spec <- n4m_pedigree()
result <- n4m_run(spec, factors = list(id = id, mother = mother, father = father))
```

Use one label per individual, in any order. Write 0 for an unknown parent.

**MATLAB / Octave (source-verified):** [`n4m.procedure(method_id, X, params, reference, Y, aux, outputFormat)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/procedure.m).

```matlab
addpath('bindings/matlab');
aux.factors.id = id;
aux.factors.mother = mother;
aux.factors.father = father;
result = n4m.procedure('utilities.genomic.pedigree', [], struct(), [], [], aux);
```

Use one label per individual, in any order. Write 0 for an unknown parent.

**JavaScript / WASM (source-verified):** [`Pedigree.run(...)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L11184).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const result = new n4m.Pedigree().run(null, undefined, { factors: { id, mother, father } });
```

Use matrices with rows, cols and a row-major Float64Array named data. Use one label per individual, in any order. Write 0 for an unknown parent.

**Rust (source-verified):** [`n4m::roles::run_procedure`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/rust/n4m/src/roles.rs).

```rust
use n4m::Context;
use n4m::roles::{run_procedure, FitInputs, NamedInput};
let ctx = Context::new()?;
let id = "utilities.genomic.pedigree";
let named = [
    NamedInput::factor("id", &id)?,
    NamedInput::factor("mother", &mother)?,
    NamedInput::factor("father", &father)?,
];
let inputs = FitInputs::without_x().named(&named);
let result = run_procedure(&ctx, id, None, &inputs)?;
let relationship = result.double_matrix("relationship")?;
```

Use one label per individual, in any order. Write 0 for an unknown parent. Use MatrixRef views and &str labels.

### Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `inbreeding` | `double` | `0.0` | Inbreeding of the founders, one for a base of unrelated inbred lines. A population that has selfed with probability s for a long time has s/(2-s). Minimum `0`. Maximum `1`. |
| `selfing` | `double` | `0.0` | Probability that an individual with one known parent is a self of this parent. Minimum `0`. Maximum `1`. |
| `groups` | `int` | `0` | Number of first rows that name groups of founders instead of individuals. Every unknown parent must then be one of these groups. The contributions output gives the expected share of each group in each individual, to use as fixed covariates. Minimum `0`. |
| `maternal_grandsire` | `bool` | `false` | Read the mother column as the father of the mother, who is herself not recorded. |
| `relationship` | `bool` | `true` | Return the full table. Choose false for a large pedigree, when only the inbreeding and the inverse are needed. |
| `inverse` | `bool` | `false` | Also return the nonzero entries of the lower triangle of the inverse, one per row with its zero-based row, its column and its value. Identical individuals, such as a self of a doubled haploid, have no inverse. |

## Explanations

### Bibliographic source

Henderson (1976). A simple method for computing the inverse of a numerator relationship matrix used in prediction of breeding values. [DOI](https://doi.org/10.2307/2529339). Quaas (1988). Additive genetic model with groups and relationships. [DOI](https://doi.org/10.3168/jds.S0022-0302%2888%2979691-5).

### Mathematical principle

The relationship of two individuals is twice the probability that two genes, one from
each, are identical by descent. Before its own entry, the row of a cross is the mean of
the rows of its two parents. The mendelian output is the additive variance that remains once the parents are
known, in units of the additive variance of the base population.

With parents $m$ and $f$, an earlier individual $j$ has
$A_{ij}=(A_{mj}+A_{fj})/2$. The diagonal is $A_{ii}=1+F_i$, and a cross has
$F_i=A_{mf}/2$. Selfing for $g$ generations gives $1-(1-F_i)/2^g$. The inverse is
$A^{-1}=(I-P)^T D^{-1}(I-P)$, where $P$ holds the halves of the parental equations and
$D$ the diagonal of mendelian variances.

With partial selfing $s$, an individual whose father is unknown is a self of its mother
with probability $s$. Both the relationships and the inbreeding are then expected values.

### Appropriate uses

Calculate the additive relationship, the inbreeding and the inverse relationship of a pedigree.

Supply one id, one mother and one father per individual, in any order. Write `0`, `*` or
`NA` for an unknown parent. A parent without a row of its own becomes a founder and
follows the listed individuals in ids. Pass the relationship with its ids to
[a mixed model](models_mixed_mixed_model.md) as the kernel of `vm(id,A)`, or to
[the single-step relationship](utilities_genomic_single_step.md). For thousands of
individuals, pass the sparse inverse in `precisions` instead and leave the
relationship out.

For a line, the optional covariate selfed gives the number of generations of selfing
after the cross of its two parents. An infinite number means a doubled haploid. A
single plant selfed once from a parent is a cross of that parent with itself.

### Limits and validation

AGHmatrix gives the same relationships for random pedigrees with selfs, backcrosses and
unknown parents. An enumeration of every transmission of the founder alleles checks
selfed generations, doubled haploids and their relatives.

The full table needs memory for the square of the number of individuals. Without it,
the inbreeding and the inverse take memory in proportion to the number of individuals.
Shares of founder groups add one number per individual and group. Diploid and additive inheritance is assumed, without sex chromosomes.

### Implementation

The native table and inverse use the generic labelled role interface.

### Sources and provenance

https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/genomic/pedigree.cpp and https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/tests/test_pedigree.py

## Catalog note

Calculate the additive relationship, inbreeding and inverse relationship of a pedigree.


_See also_: [methods index](index.md).