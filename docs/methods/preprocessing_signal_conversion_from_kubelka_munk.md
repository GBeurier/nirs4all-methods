# `from_kubelka_munk` — n4m.transform.signal_conversion.from_kubelka_munk

_Namespace_: **`n4m.transform.signal_conversion`** · _Fully-qualified_: `n4m.transform.signal_conversion.from_kubelka_munk` · _Catalog id_: `preprocessing.signal_conversion.from_kubelka_munk`

## API surface

**C ABI:** no standalone exported symbol is declared for this method.

**Python (source-verified):** [`FromKubelkaMunk(*, is_percent=False)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L7082).

```python
from n4m.roles import FromKubelkaMunk

model = FromKubelkaMunk()
model.fit(X_train)
transformed = model.transform(X_new)
```

Use one sample per row. Keep the same columns for new samples in X_new.

**R (source-verified):** [`n4m_from_kubelka_munk(is_percent = FALSE)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L1819).

```r
library(n4m)
spec <- n4m_from_kubelka_munk()
fit <- n4m_estimator_fit(spec, X_train)
transformed <- n4m_estimator_transform(fit, X_new)
```

Use training and new spectra with the same columns in the same order.

**MATLAB / Octave (source-verified):** [`n4m.RolePipeline(steps, featureNames, options)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/RolePipeline.m).

```matlab
addpath('bindings/matlab');
step = struct('method_id', 'preprocessing.signal_conversion.from_kubelka_munk');
model = n4m.RolePipeline({step});
model.fit(X_train, []);
transformed = model.transform(X_new);
model.close();
```

Use training and new spectra with the same columns in the same order.

**JavaScript / WASM (source-verified):** [`FromKubelkaMunk.fit(X_train)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L7732).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const model = new n4m.FromKubelkaMunk();
let transformed;
try {
  model.fit(X_train);
  transformed = model.transform(X_new);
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
let id = "preprocessing.signal_conversion.from_kubelka_munk";
let inputs = FitInputs::new(x);
let mut model = Estimator::new(&ctx, id, None)?;
model.fit(&ctx, &inputs)?;
let transformed = model.transform(&ctx, x_new)?;
```

Represent matrices with n4m::MatrixRef. x contains one sample per row. Keep the same column order for new samples in x_new.

### Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `is_percent` | `bool` | `false` | Interpret the supplied or returned reflectance according to the percentage convention for this conversion. |

## Explanations

### Bibliographic source

Kubelka & Munk (1931), *Ein Beitrag zur Optik der Farbanstriche*, Zeitschrift für Technische Physik 12, 593–601; English translation: https://doi.org/10.1002/col.5080010404.

### Mathematical principle

The remission function $F=(1-R)^2/(2R)$ is inverted on $R\in(0,1]$: $R$ is the smaller root of $R^2-2(1+F)R+1=0$, evaluated as $R=1/(1+F+\sqrt{F(F+2)})$, which avoids the cancellation of $1+F-\sqrt{F(F+2)}$ for large $F$. `is_percent` scales the output by 100.

### Appropriate uses

Returning Kubelka–Munk spectra to diffuse reflectance, for example before computing apparent absorbance log(1/R) for software that expects it.

### Limits and validation

Only the infinite-layer two-flux model is inverted; its physical assumptions are those of the forward transform. Negative $F$ has no reflectance and gives NaN, NaN propagates and $F=+\infty$ gives $R=0$. A forward transform that clamped $R$ to $[\epsilon,1-\epsilon]$ is not undone.

### Implementation

The native `preprocessing.signal_conversion.from_kubelka_munk` transformer is exposed as FromKubelkaMunk through the generated Python and JS roles and as n4m_from_kubelka_munk in R, with width-only WTD1 state. The color-matching-ml profile clamps negative K/S to zero and evaluates the direct subtracted radical. The historical bracketing solve is a development check of the reciprocal formula.

### Sources and provenance

https://doi.org/10.1002/col.5080010404; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/preprocessing/signal_conversion/reference_conversions.cpp; https://github.com/GBeurier/nirs4all-methods/blob/main/parity/spectral_conversions/generate.py

## Qualification

Primary reference: color_metrics.KS_to_reflectance 7a89d494e58b84ac31f31e2ffb4c326f060aabec.
Strictly positive K/S from approximately 3.57e-4 to 54.5982 on three widths, with fractional and percent output. Zero, negative and extreme K/S are outside measured coverage.

[Package source or manual](https://github.com/Nshakib30/color-matching-ml/blob/7a89d494e58b84ac31f31e2ffb4c326f060aabec/src/physics/color_metrics.py)

Pinned color-matching-ml repository function, checked byte-for-byte before import. The is_percent option converts units. 6/6 portable CLI cells within atol 1e-12 + rtol 1e-10. Maximum absolute 4.72511e-13 and relative 3.34498e-13.

Strictly positive K/S from approximately 3.57e-4 to 54.5982 on three widths, with fractional and percent output. Zero, negative and extreme K/S are outside measured coverage.
Full reflectance spectra.

6/6 portable CLI cells within atol 1e-12 + rtol 1e-10. Maximum absolute 4.72511e-13 and relative 3.34498e-13.
`benchmarks/cross_binding/tests/test_s17a_published.py:test_published_profile`

## Catalog note

Inverse Kubelka-Munk function through the shared n4m_estimator_* role API, available since project 1.5.2 with ABI 2.24.0 unchanged: R = 1 / (1 + F + sqrt(F (F + 2))), the root in (0, 1] of F = (1 - R)^2 / (2 R), written without cancellation. is_percent scales the output by 100. F < 0 gives NaN; NaN propagates. Width-only WTD1 state.


_See also_: [methods index](index.md).