# `pp_rnv` — Robust normal variate (RNV)

_Group_: **Preprocessing** · _C ABI_: `n4m_transform_robust_snv_*`

## Description

Robust SNV using median + k * MAD.

## Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `with_center` | `bool` | `true` | Subtract the row median before robust normalization. |
| `with_scale` | `bool` | `true` | Divide by the scaled median absolute difference or absolute intensity. |
| `k` | `double` | `1.4826` | Multiplier on median absolute dispersion used to estimate robust scale. Minimum `0.0`. |
| `zero_spread` | `enum` | `"unscaled"` | The default `unscaled` uses unit scale for zero MAD. With `zero`, a non-positive or non-finite scale produces a zero row as in mioXpektron 0.0.4. Values are `unscaled`, `zero`. |
| `nan_policy` | `enum` | `"propagate"` | The default `propagate` includes NaNs in the median inputs. Use `omit` to skip them as in mioXpektron 0.0.4. Values are `propagate`, `omit`. |
| `nonfinite_output` | `enum` | `"keep"` | The default `keep` retains non-finite normalized values. Use `zero` to replace them with zero as in mioXpektron 0.0.4. Values are `keep`, `zero`. |
| `preset` | `enum` | `"none"` | `preset="mioxpektron"` sets `zero_spread=zero`, `nan_policy=omit`, `nonfinite_output=zero` (mioXpektron 0.0.4). Values are `none`, `mioxpektron`, `desctools`. |

### Presets

`preset="<id>"` applies the values below. Fixed values are the package's conventions; an explicit other value is refused. Defaults are package argument defaults that an explicit value overrides. An explicit value equal to the catalog default counts as unset under a preset; use `preset="none"` to run with explicit options only.

| Preset | Reference | Fixed | Defaults |
|---|---|---|---|
| `mioxpektron` | mioXpektron 0.0.4 robust SNV | `zero_spread=zero`, `nan_policy=omit`, `nonfinite_output=zero` | — |
| `desctools` | DescTools 0.99.60 RobScale on finite rows (zero denominator retained) | `mad_denominator=literal` | — |

## API and bindings

**C ABI (ABI 2):** [`n4m_transform_robust_snv_create`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/scatter.h#L50) · [`n4m_transform_robust_snv_destroy`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/scatter.h#L53) · [`n4m_transform_robust_snv_transform`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/scatter.h#L54). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`RNV(*, with_center=True, with_scale=True, k=1.4826, zero_spread='unscaled', nan_policy='propagate', nonfinite_output='keep', preset='none')`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L6834).

```python
from n4m.roles import RNV

model = RNV()
model.fit(X_train)
transformed = model.transform(X_new)
```

Use one sample per row. Keep the same columns for new samples in X_new.

**R (source-verified):** [`n4m_robust_snv(with_center = TRUE, with_scale = TRUE, k = 1.4826, zero_spread = "unscaled", nan_policy = "propagate", nonfinite_output = "keep", preset = "none")`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L1779).

```r
library(n4m)
spec <- n4m_robust_snv()
fit <- n4m_estimator_fit(spec, X_train)
transformed <- n4m_estimator_transform(fit, X_new)
```

Use training and new spectra with the same columns in the same order.

**MATLAB / Octave (source-verified):** [`n4m.RolePipeline(steps, featureNames, options)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/RolePipeline.m).

```matlab
addpath('bindings/matlab');
step = struct('method_id', 'preprocessing.scatter.robust_snv');
model = n4m.RolePipeline({step});
model.fit(X_train, []);
transformed = model.transform(X_new);
model.close();
```

Use training and new spectra with the same columns in the same order.

**JavaScript / WASM (source-verified):** [`RNV.fit(X_train)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L7495).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const model = new n4m.RNV();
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
let id = "preprocessing.scatter.robust_snv";
let inputs = FitInputs::new(x);
let mut model = Estimator::new(&ctx, id, None)?;
model.fit(&ctx, &inputs)?;
let transformed = model.transform(&ctx, x_new)?;
```

Represent matrices with n4m::MatrixRef. x contains one sample per row. Keep the same column order for new samples in x_new.

## Explanations

### Bibliographic source

Guo, Wu & Massart (1999), *The robust normal variate transform for pattern recognition with near-infrared data*, Analytica Chimica Acta 382, 87–103, https://doi.org/10.1016/S0003-2670(98)00737-5.

### Mathematical principle

For each row, RNV subtracts its median and divides by `k` times its median absolute deviation, according to the enabled centering/scaling flags. The default $k=1.4826$ makes MAD consistent for Gaussian scale.

### Appropriate uses

Scatter normalization when isolated spikes or intense bands would destabilize the mean and standard deviation used by SNV.

### Limits and validation

MAD is zero for sufficiently flat or tied spectra, requiring guarded behaviour, and robust row scaling can still erase meaningful absolute intensity. It does not model wavelength-local scatter.

### Implementation

`n4m.transform.scatter.RNV` uses `n4m_transform_robust_snv_*`; median/MAD selection and flags are implemented in `preprocessing/scatter/robust_snv.c`.

The ABI-2 implementation is the `n4m_transform_robust_snv_*` lifecycle in libn4m.

### Sources and provenance

https://doi.org/10.1016/S0003-2670(98)00737-5; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/preprocessing/scatter/robust_snv.c

## Qualification

Primary reference: mioXpektron.normalization.robust_snv_normalization 0.0.4.
Centered and scaled spectra with k mapped to mad_scale. Three campaign widths, a planted outlier, a constant spectrum and a nonconstant zero-MAD spectrum. The two measured factors are 1.4826 and 1.37.

[Package source or manual](https://mioxpektron.readthedocs.io/en/latest/modules/normalization.html)

Use preset=mioxpektron and call the published normalization independently per spectrum. 6/6 portable CLI cells passed exactly (maximum absolute and relative differences 0).

- Secondary: Octave mad 10.3.0 (`equivalent-on-domain`). Median and 1.4826 times median absolute deviation per spectrum, finite data with nonzero scale.

- Secondary: stats::mad 4.3.3 (`equivalent-on-domain`). Median and 1.4826 times median absolute deviation per spectrum, finite data with nonzero scale.

Centered and scaled spectra with k mapped to mad_scale. Three campaign widths, a planted outlier, a constant spectrum and a nonconstant zero-MAD spectrum. The two measured factors are 1.4826 and 1.37.
Complete normalized spectra including zero-MAD rows.

6/6 portable CLI cells passed exactly (maximum absolute and relative differences 0). Elementwise atol 1e-12 + rtol 1e-10.
`benchmarks/cross_binding/tests/test_s17a_published.py:test_published_profile`


---

_See also_: [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)