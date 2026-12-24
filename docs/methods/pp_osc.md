# `pp_osc` — Orthogonal signal correction (O-PLS orthogonal filter)

_Group_: **Feature extraction** · _C ABI_: `n4m_transform_osc_*`

## Description

Orthogonal signal correction by the O-PLS orthogonal filter (Trygg and Wold, 2002).

## Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `n_components` | `int` | `1` | Number of response-orthogonal spectral directions to remove. Minimum `1`. |
| `scale` | `bool` | `true` | Use calibration column means and sample standard deviations for the fit, then restore the input intensity scale. |

## API and bindings

**C ABI (ABI 2):** [`n4m_transform_osc_create`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/orthogonalization.h#L13) · [`n4m_transform_osc_destroy`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/orthogonalization.h#L15) · [`n4m_transform_osc_fit`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/orthogonalization.h#L16) · [`n4m_transform_osc_inverse_transform`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/orthogonalization.h#L22) · [`n4m_transform_osc_is_fitted`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/orthogonalization.h#L25) · [`n4m_transform_osc_transform`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/orthogonalization.h#L19). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`OSC(*, n_components=1, scale=True)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L6123).

```python
from n4m.roles import OSC

model = OSC()
model.fit(X_train, y_train)
transformed = model.transform(X_new)
```

Use one sample per row. Put the corresponding measured responses in y_train. Keep the same columns for new samples in X_new.

**R (source-verified):** [`n4m_osc(n_components = 1L, scale = TRUE)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L1615).

```r
library(n4m)
spec <- n4m_osc()
fit <- n4m_estimator_fit(spec, X_train, y = y_train)
transformed <- n4m_estimator_transform(fit, X_new)
```

Use training and new spectra with the same columns in the same order. Match the response to the sample rows.

**MATLAB / Octave (source-verified):** [`n4m.RolePipeline(steps, featureNames, options)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/RolePipeline.m).

```matlab
addpath('bindings/matlab');
step = struct('method_id', 'preprocessing.orthogonalization.osc');
model = n4m.RolePipeline({step});
model.fit(X_train, y_train);
transformed = model.transform(X_new);
model.close();
```

Use training and new spectra with the same columns in the same order. Match the response to the sample rows.

**JavaScript / WASM (source-verified):** [`OSC.fit(X_train, y_train)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L6663).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const model = new n4m.OSC();
let transformed;
try {
  model.fit(X_train, y_train);
  transformed = model.transform(X_new);
} finally {
  model.dispose();
}
```

Use matrices with rows, cols and a row-major Float64Array named data. Use one sample per row. Put the corresponding measured responses in y_train. Keep the same columns for new samples in X_new.

**Rust (source-verified):** [`n4m::roles::Estimator::new`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/rust/n4m/src/roles.rs).

```rust
use n4m::Context;
use n4m::roles::{Estimator, FitInputs};

let ctx = Context::new()?;
let id = "preprocessing.orthogonalization.osc";
let inputs = FitInputs::new(x).y(y);
let mut model = Estimator::new(&ctx, id, None)?;
model.fit(&ctx, &inputs)?;
let transformed = model.transform(&ctx, x_new)?;
```

Represent matrices with n4m::MatrixRef. x contains one sample per row. y holds the corresponding measured responses. Keep the same column order for new samples in x_new.

## Explanations

### Bibliographic source

Trygg & Wold (2002), *Orthogonal projections to latent structures (O-PLS)*, Journal of Chemometrics 16(3), 119–128, https://doi.org/10.1002/cem.695. The earlier orthogonal signal correction of Wold, Antti, Lindgren & Öhman (1998), *Orthogonal signal correction of near-infrared spectra*, Chemometrics and Intelligent Laboratory Systems 44(1–2), 175–185, https://doi.org/10.1016/S0169-7439(98)00109-9, is the historical method; it is not the algorithm implemented here.

### Mathematical principle

For a univariate response $y$, with $X$ and $y$ centred and scaled when `scale=True`, the predictive weight is $w=X^{T}y/\lVert X^{T}y\rVert$. Each orthogonal component takes the score $t=Xw$ and loading $p=X^{T}t/(t^{T}t)$, removes the part of $p$ along $w$ to give $w_\perp=(p-(p^{T}w)w)/\lVert\cdot\rVert$, then $t_\perp=Xw_\perp$, $p_\perp=X^{T}t_\perp/(t_\perp^{T}t_\perp)$, and deflates $X\leftarrow X-t_\perp p_\perp^{T}$. The weights and loadings of the retained components are stored; a new row is deflated by the same sequence ($t_\perp=xw_\perp$, $x\leftarrow x-t_\perp p_\perp$) and returned on the input scale. At most $\min(n_{features}-1,\,n_{samples}-2)$ components are fitted, and fitting stops early when a direction vanishes.

### Appropriate uses

Supervised removal of structured spectral variation known to be unrelated to the calibration target.

### Limits and validation

OSC uses the response and therefore must be fit inside every validation fold. If the calibration set is small or confounded, it can remove transferable analyte signal; component count needs validation. With `scale=True` the columns of $X$ and $y$ are centred and scaled by their sample standard deviation (a deviation below 1e-10 is replaced by 1) and the corrected spectra are returned on the input scale. With `scale=False` nothing is centred or scaled, so the filter acts on the raw, uncentred matrix; pyopls with `scale=False` still centres; the direct comparison supplies both implementations the same centered calibration. A centred $X$ of rank one has no orthogonal variation: the native returns $X$ unchanged, where pyopls normalises rounding noise. The response must be univariate, a response with no covariance with $X$ is refused, and the operator is not invertible.

### Implementation

`n4m.transform.orthogonalization.OSC` wraps `n4m_transform_osc_*`; the O-PLS component extraction and deflation are in `preprocessing/orthogonalization/osc.c`.

The ABI-2 implementation is the `n4m_transform_osc_*` lifecycle in libn4m.

### Sources and provenance

https://doi.org/10.1002/cem.695; https://doi.org/10.1016/S0169-7439(98)00109-9; https://github.com/BiRG/pyopls; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/preprocessing/orthogonalization/osc.c

## Qualification

Primary reference: pyopls.OPLS (centered inputs) 20.3.post1.
Common centered X and univariate y, centered calibration rank above the number of components, and scale=False in both implementations.

[Package source or manual](https://github.com/BiRG/pyopls)

Direct O-PLS transform on common centered calibration. Raw-scale output after an internal autoscaling fit uses native qualification.

- Secondary: ml-pls oplsNipals 4.4.1 (`equivalent-on-domain`). One supervised orthogonal direction on centered predictors and centered response.

Three centered 32 × 8 designs, one and two orthogonal components and six held-out rows.
Complete held-out array.

Elementwise atol 1e-12 + rtol 1e-10. Six of six pass; maximum absolute 5.10703e-15 and relative 5.02460e-13.
`benchmarks/cross_binding/tests/test_s20b_published.py:test_centered_osc`


---

_See also_: [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)