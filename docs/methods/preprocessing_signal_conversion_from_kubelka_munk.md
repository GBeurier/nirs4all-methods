# `from_kubelka_munk` — n4m.transform.signal_conversion.from_kubelka_munk

_Namespace_: **`n4m.transform.signal_conversion`** · _Fully-qualified_: `n4m.transform.signal_conversion.from_kubelka_munk` · _Catalog id_: `preprocessing.signal_conversion.from_kubelka_munk`

## API surface

**C ABI:** no standalone exported symbol is declared for this method.

**Python (source-verified):** [`FromKubelkaMunk(*, is_percent=False)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L7557).

```python
from n4m.roles import FromKubelkaMunk

model = FromKubelkaMunk()
model.fit(X_train)
transformed = model.transform(X_new)
```

Use one sample per row. Keep the same columns for new samples in X_new.

**R (source-verified):** [`n4m_from_kubelka_munk(is_percent = FALSE)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L1905).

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

**JavaScript / WASM (source-verified):** [`FromKubelkaMunk.fit(X_train)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L8147).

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

Kubelka & Munk (1931), *Ein Beitrag zur Optik der Farbanstriche*, Zeitschrift für Technische Physik 12, 593–601; English translation: https://www.graphics.cornell.edu/~westin/pubs/kubelka.pdf.

### Mathematical principle

The remission function $F=(1-R)^2/(2R)$ is inverted on $R\in(0,1]$: $R$ is the smaller root of $R^2-2(1+F)R+1=0$, evaluated as $R=1/(1+F+\sqrt{F(F+2)})$, which avoids the cancellation of $1+F-\sqrt{F(F+2)}$ for large $F$. `is_percent` scales the output by 100.

### Appropriate uses

Returning Kubelka–Munk spectra to diffuse reflectance, for example before computing apparent absorbance log(1/R) for software that expects it.

### Limits and validation

Negative values give NaN. Clipping in the forward transform loses information.

### Implementation

The reciprocal form avoids subtraction of two nearly equal numbers at large positive values of $F$.

### Sources and provenance

https://www.graphics.cornell.edu/~westin/pubs/kubelka.pdf; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/preprocessing/signal_conversion/reference_conversions.cpp

## Qualification

Comparison with [color_metrics.KS_to_reflectance 7a89d494e58b84ac31f31e2ffb4c326f060aabec](https://github.com/Nshakib30/color-matching-ml/blob/7a89d494e58b84ac31f31e2ffb4c326f060aabec/src/physics/color_metrics.py).

The comparison covered positive inputs and both output units. It excluded zero, negative and extreme values.


_See also_: [methods index](index.md).