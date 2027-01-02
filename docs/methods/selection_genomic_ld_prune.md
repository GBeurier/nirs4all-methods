# `ld_prune` — Local linkage disequilibrium pruning

_Python_ `n4m.roles.LDPrune` · _Catalogue ID_ `selection.genomic.ld_prune`

## API surface

**C ABI:** no standalone exported symbol is declared for this method.

**Python (source-verified):** [`LDPrune(*, window_size=50, threshold=0.8)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L9027).

```python
from n4m.roles import LDPrune

model = LDPrune()
model.fit(X_train, feature_groups=feature_groups)
selected = model.transform(X_new)
```

Use one sample per row. Assign a group code to each column. Keep the same columns for new samples in X_new.

**R (source-verified):** [`n4m_ld_prune(window_size = 50L, threshold = 0.8)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L2055).

```r
library(n4m)
spec <- n4m_ld_prune()
fit <- n4m_estimator_fit(spec, X_train, feature_groups = feature_groups)
transformed <- n4m_estimator_transform(fit, X_new)
```

Supply marker doses from 0 to 2, with the same markers in the same order for new samples. Give a group ID for each column.

**MATLAB / Octave (source-verified):** [`n4m.RolePipeline(steps, featureNames, options)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/RolePipeline.m).

```matlab
addpath('bindings/matlab');
step = struct('method_id', 'selection.genomic.ld_prune');
model = n4m.RolePipeline({step});
model.fit(X_train, [], struct('feature_groups', feature_groups));
transformed = model.transform(X_new);
model.close();
```

Supply marker doses from 0 to 2, with the same markers in the same order for new samples. Give a group ID for each column.

**JavaScript / WASM (source-verified):** [`LDPrune.fit(X_train, undefined, { featureGroups: feature_groups })`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L9109).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const model = new n4m.LDPrune();
let selected;
try {
  model.fit(X_train, undefined, { featureGroups: feature_groups });
  selected = model.transform(X_new);
} finally {
  model.dispose();
}
```

Use matrices with rows, cols and a row-major Float64Array named data. Use one sample per row. Assign a group code to each column. Keep the same columns for new samples in X_new.

**Rust (source-verified):** [`n4m::roles::Estimator::new`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/rust/n4m/src/roles.rs).

```rust
use n4m::Context;
use n4m::roles::{Estimator, FitInputs};

let ctx = Context::new()?;
let id = "selection.genomic.ld_prune";
let inputs = FitInputs::new(x).feature_groups(&feature_groups);
let mut model = Estimator::new(&ctx, id, None)?;
model.fit(&ctx, &inputs)?;
let selected = model.selected_indices()?;
let transformed = model.transform(&ctx, x_new)?;
```

Represent matrices with n4m::MatrixRef. x contains one sample per row. Use one integer group code per feature. Keep the same column order for new samples in x_new.

### Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `window_size` | `int` | `50` | Number of eligible loci including the current one. One disables pairwise removal. Minimum `1`. Maximum `2147483647`. |
| `threshold` | `double` | `0.8` | Largest squared Pearson correlation retained. Equality keeps the later marker. Minimum `0`. Maximum `1`. |

## Explanations

### Bibliographic source

Purcell et al. (2007). PLINK, a tool set for whole-genome association and population-based linkage analyses. DOI [10.1086/519795](https://doi.org/10.1086/519795).

### Mathematical principle

Ignore constant and unobserved loci. Scan once from left to right, advancing one eligible locus at a time. Compare each locus with retained predecessors in the current window. Reset the window at a chromosome change. Fit on training genotypes only. New rows keep those columns and any missing calls.

Let $m_{ij}=x_{ij}-\bar x_j$ for observed dose $x_{ij}$ of training genotype $i$ at locus $j$.
The mean $\bar x_j$ uses observed calls. Set $m_{ij}=0$ at missing calls. With $m_j$ denoting
the column, compute $r_{jk}^2=(m_j^T m_k)^2/[(m_j^T m_j)(m_k^T m_k)]$.
Discard $j$ if any retained locus $k$ on the same chromosome satisfies $0<j-k<w$ and
$r_{jk}^2>t$, where $w$ is the window size and $t$ the threshold.

### Appropriate uses

Thin a marker panel by removing locally redundant allele counts within each chromosome.

### Limits and validation

Use a physically ordered panel when several loci tag the same inherited segment. Supply
chromosome labels in feature_groups and optionally positions in axis. Each chromosome occupies
one block. Positions must be nondecreasing within a block. Pruning depends on this order.

For example, adjacent columns with doses (0, 1, 2) and (2, 1, 0) have squared correlation one.
At a threshold of 0.8 only the first survives on the same chromosome. Both survive across a
chromosome boundary. Different tie rules in other pruning software can change the support.

### Implementation

The calculation is implemented in `cpp/src/core/estimator/genomic_adapters.cpp`.

### Sources and provenance

https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/genomic/prune.cpp and https://github.com/GBeurier/nirs4all-methods/blob/main/parity/genomic/marker_roles.R

## Qualification

Comparison with gaston::LD and chromosome-local keep-first traversal 1.6.

Two 24 by 10 panels with two chromosomes, duplicate and complementary calls and windows of 2 and 50 loci.

`benchmarks/cross_binding/tests/test_genomic_references.py:test_genomic_reference`

## Catalog note

Keep the first marker in a local group of correlated markers on the same chromosome. Supply diploid doses in [0, 2] with NaN for missing calls.


_See also_: [methods index](index.md).