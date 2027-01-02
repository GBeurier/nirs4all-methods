# `panel_stability` — n4m.diagnostics.genomic.panel_stability

_Namespace_: **`n4m.diagnostics.genomic`** · _Fully-qualified_: `n4m.diagnostics.genomic.panel_stability` · _Catalog id_: `diagnostics.genomic.panel_stability`

## API surface

**C ABI:** no standalone exported symbol is declared for this method.

**Python (source-verified):** [`PanelStability(*, n_draws=999, seed=375, exhaustive=False)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L10549).

```python
from n4m.roles import PanelStability

result = PanelStability().run(X, factors={"chromosome": chromosome, "maf_bin": maf_bin})
```

Use a binary replicate by marker matrix X and a chromosome and frequency bin per marker.

**R (source-verified):** [`n4m_panel_stability(n_draws = 999L, seed = 375L, exhaustive = FALSE)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L2296).

```r
library(n4m)
spec <- n4m_panel_stability()
result <- n4m_run(spec, X, factors = list(chromosome = chromosome, maf_bin = maf_bin))
```

Use a binary replicate by marker matrix X and a chromosome and frequency bin per marker.

**MATLAB / Octave (source-verified):** [`n4m.procedure(method_id, X, params, reference, Y, aux, outputFormat)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/procedure.m).

```matlab
addpath('bindings/matlab');
aux.factors.chromosome = chromosome;
aux.factors.maf_bin = maf_bin;
result = n4m.procedure('diagnostics.genomic.panel_stability', X, struct(), [], [], aux);
```

Use a binary replicate by marker matrix X and a chromosome and frequency bin per marker.

**JavaScript / WASM (source-verified):** [`PanelStability.run(...)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L10797).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const result = new n4m.PanelStability().run(X, undefined, { factors: { chromosome, maf_bin } });
```

Use matrices with rows, cols and a row-major Float64Array named data. Use a binary replicate by marker matrix X and a chromosome and frequency bin per marker.

**Rust (source-verified):** [`n4m::roles::run_procedure`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/rust/n4m/src/roles.rs).

```rust
use n4m::Context;
use n4m::roles::{FitInputs, NamedInput, run_procedure};
let ctx = Context::new()?;
let id = "diagnostics.genomic.panel_stability";
let labels = [
    NamedInput::factor("chromosome", &chromosome)?,
    NamedInput::factor("maf_bin", &maf_bin)?,
];
let inputs = FitInputs::new(x).named(&labels);
let result = run_procedure(&ctx, id, None, &inputs)?;
let mean = result.scalar("mean")?;
```

Use a binary replicate by marker matrix X and a chromosome and frequency bin per marker. Use MatrixRef views and &str labels.

### Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `n_draws` | `int` | `999` | Number of simulated sets of matched panels when no recorded draws are supplied. Minimum `1`. |
| `seed` | `int` | `375` | Seed used to sample matched panels. Minimum `0`. |
| `exhaustive` | `bool` | `false` | Use the exact tail for a supplied complete enumeration. |

## Explanations

### Bibliographic source

SciPy. [Jaccard dissimilarity of binary vectors](https://docs.scipy.org/doc/scipy/reference/generated/scipy.spatial.distance.jaccard.html).

### Mathematical principle

For each replicate draw the observed number of markers without replacement within
each stratum. Compare the observed mean pairwise overlap with the distribution across
random sets of replicates. Inclusion gives the proportion selecting each marker.

For panels $A$ and $B$ the Jaccard similarity is $|A\cap B|/|A\cup B|$.
If $b$ of $D$ simulated means reach the observed mean, the upper tail is
$(b+1)/(D+1)$. Exhaustive enumeration uses $b/D$. Excess is the observed mean
minus the mean under this null model.

### Appropriate uses

Measure how often marker panels overlap beyond the overlap expected from matched random panels.

Use one binary selection row per replicate and a common eligible marker universe in
the columns. Supply a chromosome label and optionally a minor allele frequency bin
for each column. The caller defines these bins before observing the selected panels.

### Limits and validation

Pairwise values and the exact tail match SciPy on an enumerated two-stratum example.
Empty unions are undefined. Recorded draws in X_target stack whole replicate matrices
vertically. Each row must match the corresponding original stratum counts.

### Implementation

The native stability calculation uses the generic labelled role interface.

### Sources and provenance

https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/genomic/stability.cpp and https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/tests/test_breeding_roles.py

## Qualification

The primary reference uses scipy.spatial.distance.jaccard and exhaustive enumeration (composed stock primitives).
Inclusion, mean overlaps and upper tail on identical recorded chromosome and frequency matched panels. No generator equivalence is asserted.

## Catalog note

Measure panel overlap against random panels matched by chromosome and allele frequency bin.


_See also_: [methods index](index.md).