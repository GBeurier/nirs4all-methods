# `parent_probabilities` — n4m.utilities.genomic.parent_probabilities

_Namespace_: **`n4m.utilities.genomic`** · _Fully-qualified_: `n4m.utilities.genomic.parent_probabilities` · _Catalog id_: `utilities.genomic.parent_probabilities`

## API surface

**C ABI:** no standalone exported symbol is declared for this method.

**Python (source-verified):** [`ParentProbabilities(*, error=0.01, inbreeding=0, approximate=False)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L10886).

```python
from n4m.roles import ParentProbabilities

result = ParentProbabilities().run(X, factors={"mother": mother, "father": father})
```

Use one row of marker calls per plant in X, with the labels of its two parents.

**R (source-verified):** [`n4m_parent_probabilities(error = 0.01, inbreeding = 0.0, approximate = FALSE)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L2381).

```r
library(n4m)
spec <- n4m_parent_probabilities()
result <- n4m_run(spec, X, factors = list(mother = mother, father = father))
```

Use one row of marker calls per plant in X, with the labels of its two parents.

**MATLAB / Octave (source-verified):** [`n4m.procedure(method_id, X, params, reference, Y, aux, outputFormat)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/procedure.m).

```matlab
addpath('bindings/matlab');
aux.factors.mother = mother;
aux.factors.father = father;
result = n4m.procedure('utilities.genomic.parent_probabilities', X, struct(), [], [], aux);
```

Use one row of marker calls per plant in X, with the labels of its two parents.

**JavaScript / WASM (source-verified):** [`ParentProbabilities.run(...)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L11148).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const result = new n4m.ParentProbabilities().run(X, undefined, { factors: { mother, father } });
```

Use matrices with rows, cols and a row-major Float64Array named data. Use one row of marker calls per plant in X, with the labels of its two parents.

**Rust (source-verified):** [`n4m::roles::run_procedure`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/rust/n4m/src/roles.rs).

```rust
use n4m::Context;
use n4m::roles::{FitInputs, NamedInput, run_procedure};
let ctx = Context::new()?;
let id = "utilities.genomic.parent_probabilities";
let labels = [
    NamedInput::factor("mother", &mother)?,
    NamedInput::factor("father", &father)?,
];
let inputs = FitInputs::new(x).named(&labels);
let result = run_procedure(&ctx, id, None, &inputs)?;
let doses = result.double_matrix("dose")?;
```

Use one row of marker calls per plant in X, with the labels of its two parents. Use MatrixRef views and &str labels.

### Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `error` | `double` | `0.01` | Probability that a call is wrong. With zero, one impossible call makes all parents linked to it inconsistent, with missing probabilities. Minimum `0`. Maximum `0.5`. |
| `inbreeding` | `double` | `0.0` | Inbreeding coefficient of the parents in the prior, one for fully inbred lines. Minimum `0`. Maximum `1`. |
| `approximate` | `bool` | `false` | Use belief propagation instead of the exact sum. The approximation is exact when the crosses form no cycle. It needs an error above zero, because around a cycle it cannot prove that calls are impossible. Markers that do not converge have missing probabilities and a zero in converged. |

## Explanations

### Bibliographic source

Elston and Stewart (1971). A general model for the genetic analysis of pedigree data. [DOI](https://doi.org/10.1159/000152448). Cannings et al. (1978). Probability functions on complex pedigrees. [DOI](https://doi.org/10.2307/1426718).

### Mathematical principle

Each parent passes one of its two alleles at random. The calculation sums over all
parental doses, one parent after the other, so that its cost depends on how tightly the
crosses link the parents and not on their number. Every marker is treated on its own.

A parent of dose $g$ passes the counted allele with probability $g/2$. With error rate
$e$, a call equals the true dose with probability $1-e$ and each other dose with
probability $e/2$. The prior dose probabilities are $q^2+Fpq$, $2pq(1-F)$ and $p^2+Fpq$,
where $p$ is half the mean call of the marker, $q=1-p$ and $F$ the inbreeding of the parents.

### Appropriate uses

Calculate the probability of each parental dose from the marker calls of the offspring.

Use one row per genotyped plant with its mother and father labels. Plants of the same
cross take one row each. A parent can be mother and father, and a self has the same label
twice. The dose output is the expected count, in the order of parents. It can enter
[hybrid GBLUP](models_genomic_hybrid_gblup.md) with `parents="any"`.

An expected dose of one can come from a heterozygous parent or from two equally likely
homozygous ones. The outputs probability_0, probability_1 and probability_2 distinguish
them. Large values of call_error point to calls that contradict the rest of the crosses.

### Limits and validation

A sum over every combination of doses checks the probabilities, the call errors and the
likelihood, with cycles, selfs, missing calls and hundreds of plants per cross. Without
errors and for inbred lines, the doses agree with
[inbred parents](utilities_genomic_inbred_parents.md) wherever that method finds a single
answer. Where it reports an ambiguous parent, this one returns the expected dose.

The exact sum builds joint tables of up to 12 parents, one table per parent. Crosses with
few testers stay well below this limit. A complete factorial with more than 11 parents on
its smaller side or a complete diallel of more than 12 parents is refused unless
`approximate` is set. Only the crosses with a call at the marker count. All parents share one allele frequency per
marker, which is a weak prior when mothers and fathers come from different pools.

### Implementation

The native sum uses the generic labelled role interface.

### Sources and provenance

https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/genomic/parentage.cpp and https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/tests/test_parent_probabilities.py

## Catalog note

Calculate the probability of each parental dose from the marker calls of the offspring.


_See also_: [methods index](index.md).