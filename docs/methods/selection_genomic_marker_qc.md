# `marker_qc` — Diploid marker quality control

_Python_ `n4m.roles.MarkerQC` · _Catalogue ID_ `selection.genomic.marker_qc`

## API surface

**C ABI:** no standalone exported symbol is declared for this method.

**Python (source-verified):** [`MarkerQC(*, min_maf=0, max_missing=1, min_hwe=0)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L9049).

```python
from n4m.roles import MarkerQC

model = MarkerQC()
model.fit(X_train)
selected = model.transform(X_new)
```

Use one sample per row. Keep the same columns for new samples in X_new.

**R (source-verified):** [`n4m_marker_qc(min_maf = 0.0, max_missing = 1.0, min_hwe = 0.0)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L2061).

```r
library(n4m)
spec <- n4m_marker_qc()
fit <- n4m_estimator_fit(spec, X_train)
transformed <- n4m_estimator_transform(fit, X_new)
```

Supply marker doses from 0 to 2, with the same markers in the same order for new samples.

**MATLAB / Octave (source-verified):** [`n4m.RolePipeline(steps, featureNames, options)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/RolePipeline.m).

```matlab
addpath('bindings/matlab');
step = struct('method_id', 'selection.genomic.marker_qc');
model = n4m.RolePipeline({step});
model.fit(X_train, []);
transformed = model.transform(X_new);
model.close();
```

Supply marker doses from 0 to 2, with the same markers in the same order for new samples.

**JavaScript / WASM (source-verified):** [`MarkerQC.fit(X_train)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L9142).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const model = new n4m.MarkerQC();
let selected;
try {
  model.fit(X_train);
  selected = model.transform(X_new);
} finally {
  model.dispose();
}
```

Use matrices with rows, cols and a row-major Float64Array named data. Use one sample per row. Keep the same columns for new samples in X_new.

**Rust (source-verified):** [`n4m::roles::Estimator::new`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/rust/n4m/src/roles.rs).

```rust
use n4m::Context;
use n4m::roles::{Estimator, FitInputs};

let ctx = Context::new()?;
let id = "selection.genomic.marker_qc";
let inputs = FitInputs::new(x);
let mut model = Estimator::new(&ctx, id, None)?;
model.fit(&ctx, &inputs)?;
let selected = model.selected_indices()?;
let transformed = model.transform(&ctx, x_new)?;
```

Represent matrices with n4m::MatrixRef. x contains one sample per row. Keep the same column order for new samples in x_new.

### Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `min_maf` | `double` | `0.0` | Minimum frequency of the less common allele among observed calls. Minimum `0`. Maximum `0.5`. |
| `max_missing` | `double` | `1.0` | Largest permitted fraction of missing calls at one locus. Minimum `0`. Maximum `1`. |
| `min_hwe` | `double` | `0.0` | Minimum exact equilibrium probability. A positive cutoff requires integer calls. Minimum `0`. Maximum `1`. |

## Explanations

### Bibliographic source

Wigginton, Cutler and Abecasis (2005). A note on exact tests of Hardy-Weinberg equilibrium. DOI [10.1086/429864](https://doi.org/10.1086/429864).

### Mathematical principle

Count the observed calls at each locus. Discard empty and constant columns, including constant heterozygotes. Apply all three cutoffs to the remaining markers. The selected columns stay in their original order and retain missing calls on transformation.

With $n$ training rows and $c$ observed doses $x_i$, the counted allele has frequency
$p=\sum_i x_i/(2c)$. Retain loci with minor frequency $\min(p,1-p)$ at least the lower limit
and missing fraction $(n-c)/n$ at most the upper limit.

For integer calls let $r$ be the minor allele count. Given $r$, the relative probability of
$h$ heterozygotes is $w_h=2^h/(h!a!b!)$, where $a=(r-h)/2$ and $b=c-a-h$ count the two
homozygotes. Sum over nonnegative integer counts. The two-sided exact probability is
$\sum_{h:w_h\le w_H}w_h/\sum_h w_h$ for the observed count $H$.

### Appropriate uses

Remove uninformative or poorly called diploid markers before fitting a genomic model.

### Limits and validation

Fit once on the training genotypes in each fold. Use one row per genotype so replicated plots
do not change the allele counts. Supply doses from zero to two and mark missing calls with NaN.
Use the same allele and column order at prediction time.

A departure from Hardy–Weinberg equilibrium can reflect inbreeding or population structure.
In a panel of inbred lines, an equilibrium filter could discard informative loci.

For example, doses 0, 1, 2 and one missing call give a minor frequency of 0.5 and a missing
fraction of 0.25. A missing limit of 0.2 removes this marker. Inspect the training frequencies,
call rates and equilibrium probabilities alongside the retained indices. The rejection flags
are 1 for no calls, 2 for a constant marker, 4 for low call rate, 8 for low frequency and 16 for
disequilibrium. Several flags may apply.

### Implementation

The calculation is implemented in `cpp/src/core/estimator/genomic_adapters.cpp`.

### Sources and provenance

https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/genomic/qc.cpp and https://github.com/GBeurier/nirs4all-methods/blob/main/parity/genomic/marker_roles.R

## Qualification

Comparison with gaston::set.stats and set.hwe(method="exact") 1.6.

Minimum MAF of 0.1 or zero and exact HWE cutoff 0.01 on two 24 by 10 panels.

`benchmarks/cross_binding/tests/test_genomic_references.py:test_genomic_reference`

## Catalog note

Filter diploid markers by minor allele frequency, missing fraction and exact Hardy-Weinberg probability. Supply diploid doses in [0, 2] with NaN for missing calls.


_See also_: [methods index](index.md).