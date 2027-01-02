# `single_step` — n4m.utilities.genomic.single_step

_Namespace_: **`n4m.utilities.genomic`** · _Fully-qualified_: `n4m.utilities.genomic.single_step` · _Catalog id_: `utilities.genomic.single_step`

## API surface

**C ABI:** no standalone exported symbol is declared for this method.

**Python (source-verified):** [`SingleStep(*, weight=0.05, align=True, tau=1, omega=1)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L10939).

```python
from n4m.roles import SingleStep

result = SingleStep().run(kernels={"A": (ids, A), "G": (genotyped, G)})
```

A is the pedigree relationship of the individuals ids. G is the genomic relationship of the individuals genotyped.

**R (source-verified):** [`n4m_single_step(weight = 0.05, align = TRUE, tau = 1.0, omega = 1.0)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L2399).

```r
library(n4m)
spec <- n4m_single_step()
dimnames(A) <- list(ids, ids)
dimnames(G) <- list(genotyped, genotyped)
result <- n4m_run(spec, kernels = list(A = A, G = G))
```

A is the pedigree relationship of the individuals ids. G is the genomic relationship of the individuals genotyped.

**MATLAB / Octave (source-verified):** [`n4m.procedure(method_id, X, params, reference, Y, aux, outputFormat)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/procedure.m).

```matlab
addpath('bindings/matlab');
aux.kernels.A = {ids, A};
aux.kernels.G = {genotyped, G};
result = n4m.procedure('utilities.genomic.single_step', [], struct(), [], [], aux);
```

A is the pedigree relationship of the individuals ids. G is the genomic relationship of the individuals genotyped.

**JavaScript / WASM (source-verified):** [`SingleStep.run(...)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L11219).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const result = new n4m.SingleStep().run(null, undefined, { kernels: { A: [ids, A], G: [genotyped, G] } });
```

Use matrices with rows, cols and a row-major Float64Array named data. A is the pedigree relationship of the individuals ids. G is the genomic relationship of the individuals genotyped.

**Rust (source-verified):** [`n4m::roles::run_procedure`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/rust/n4m/src/roles.rs).

```rust
use n4m::Context;
use n4m::roles::{run_procedure, FitInputs, NamedInput};
let ctx = Context::new()?;
let id = "utilities.genomic.single_step";
let named = [
    NamedInput::kernel("A", a, &ids)?,
    NamedInput::kernel("G", g, &genotyped)?,
];
let inputs = FitInputs::without_x().named(&named);
let result = run_procedure(&ctx, id, None, &inputs)?;
let relationship = result.double_matrix("relationship")?;
```

A is the pedigree relationship of the individuals ids. G is the genomic relationship of the individuals genotyped. Use MatrixRef views and &str labels.

### Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `weight` | `double` | `0.05` | Share of the pedigree relationship in the genomic relationship. Markers do not explain all genetic variance, and a small share also makes G invertible. Minimum `0`. Maximum `1`. |
| `align` | `bool` | `true` | Match the mean and the mean diagonal of G to those of the pedigree before blending. |
| `tau` | `double` | `1.0` | Weight of the inverse genomic relationship. With tau and omega both zero the result is the pedigree relationship. Minimum `0`. |
| `omega` | `double` | `1.0` | Weight of the inverse pedigree relationship of the genotyped individuals. Values of tau and omega other than one change the scale of the predictions. |

## Explanations

### Bibliographic source

Legarra et al. (2009). A relationship matrix including full pedigree and genomic information. [DOI](https://doi.org/10.3168/jds.2009-2061). Christensen and Lund (2010). Genomic prediction when some animals are not genotyped. [DOI](https://doi.org/10.1186/1297-9686-42-2).

### Mathematical principle

Markers replace the pedigree relationships of the genotyped individuals. The difference
spreads to all others by their regression on the genotyped individuals. G measures
relationships from the marker frequencies and A from the founders, so `align` first
brings G to the same base.

Let block 2 hold the genotyped individuals. Alignment replaces $G$ by $a+bG$, with $a$
and $b$ chosen so that the mean of all elements and the mean of the diagonal equal those
of $A_{22}$. With weight $w$, $G_w=(1-w)G+wA_{22}$. The combined relationship $H$ has the inverse

$H^{-1}=A^{-1}+\begin{pmatrix}0&0\\0&\tau G_w^{-1}-\omega A_{22}^{-1}\end{pmatrix}.$

Elimination of the other individuals from the sparse $A^{-1}$ leaves $A_{22}^{-1}$.

### Appropriate uses

Combine a pedigree and marker data when only some individuals have marker data.

Supply two labelled kernels. A is the relationship of all individuals, for instance from
[the pedigree](utilities_genomic_pedigree.md). G is the genomic relationship of those with marker data.
The result follows the order of A. Use it as the kernel of `vm(id,H)` in
[a mixed model](models_mixed_mixed_model.md), where individuals without marker data
borrow information from their relatives.

For a large pedigree pass the sparse inverse of A in precisions, as the pedigree returns
it. The result is then the inverse of H by its entries, to use in the precisions of the
mixed model. The full relationship is never built.

### Limits and validation

AGHmatrix gives the same matrix without alignment or blending, with equal and unequal
weights. A dense calculation of the inverse above checks all options together.

Two clones with marker data make the pedigree block singular and are refused. Keep one
of them. With kernels the result is dense and needs memory for the square of the number
of individuals. With the sparse inverse, memory grows with the square of the number of
genotyped individuals and time with its cube. Both routes give the same numbers.

### Implementation

The native combination uses the generic labelled role interface.

### Sources and provenance

https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/genomic/pedigree.cpp and https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/tests/test_pedigree.py

## Catalog note

Combine pedigree and genomic relationships of individuals with and without marker data.


_See also_: [methods index](index.md).