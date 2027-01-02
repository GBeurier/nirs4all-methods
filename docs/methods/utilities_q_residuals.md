# `q_residuals` — n4m.outlier_detection.q_residuals

_Namespace_: **`n4m.outlier_detection`** · _Fully-qualified_: `n4m.outlier_detection.q_residuals` · _Catalog id_: `utilities.q_residuals`

## API surface

**C ABI:** [`n4m_outlier_detection_q_residuals`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/outlier_detection.h#L178). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`QResiduals(*, n_components=5, alpha=0.05, preset='none')`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L10279).

```python
from n4m.roles import QResiduals

result = QResiduals().run(X)
```

Use one sample per row.

**R (source-verified):** [`n4m_q_residuals(n_components = 5L, alpha = 0.05, preset = "none")`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L2251).

```r
library(n4m)
spec <- n4m_q_residuals()
result <- n4m_run(spec, X)
```

Use one row per sample and one column per feature.

**MATLAB / Octave (source-verified):** [`n4m.procedure(method_id, X, params, reference, Y, aux, outputFormat)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/procedure.m).

```matlab
addpath('bindings/matlab');
result = n4m.procedure('utilities.q_residuals', X);
```

Use one row per sample and one column per feature.

**JavaScript / WASM (source-verified):** [`QResiduals.run(X)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L10512).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const result = new n4m.QResiduals().run(X);
```

Use matrices with rows, cols and a row-major Float64Array named data. Use one sample per row.

**Rust (source-verified):** [`n4m::roles::run_procedure`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/rust/n4m/src/roles.rs).

```rust
use n4m::Context;
use n4m::roles::{FitInputs, run_procedure};

let ctx = Context::new()?;
let id = "utilities.q_residuals";
let inputs = FitInputs::new(x);
let result = run_procedure(&ctx, id, None, &inputs)?;
let q = result.double_matrix("q")?;
```

Represent matrices with n4m::MatrixRef. x contains one sample per row.

### Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `n_components` | `int` | `5` | Number of latent components extracted (k). Minimum `1`. |
| `alpha` | `double` | `0.05` | Upper-tail probability of the fitted residual-space control limit. Minimum `0.0`. Maximum `1.0`. |
| `preset` | `enum` | `"none"` | The specproc preset uses the limiting Jackson approximation for absolute power below 0.001. Values are `none`, `specproc`. |

### Presets

`preset="<id>"` applies the values below. Fixed values are the package's conventions; an explicit other value is refused. Defaults are package argument defaults that an explicit value overrides. An explicit value equal to the catalog default counts as unset under a preset; use `preset="none"` to run with explicit options only.

| Preset | Reference | Fixed | Defaults |
|---|---|---|---|
| `specproc` | specProc 0.9.0 q_residuals (Jackson limit) | `power_limit=near_zero` | — |

## Explanations

### Bibliographic source

Jackson & Mudholkar (1979), *Control Procedures for Residuals Associated With Principal Component Analysis*, Technometrics 21, 341–349, https://doi.org/10.1080/00401706.1979.10489779.

### Mathematical principle

After column centering (the corrected two-pass mean shared with Hotelling T²) and compact SVD, the first $k$ components reconstruct each row. $Q_i=\|x_i-\hat x_i\|_2^2$. The upper limit uses the Jackson–Mudholkar moment approximation from residual eigenvalue sums $\theta_1,\theta_2,\theta_3$ and the upper standard-normal quantile $c_\alpha$ at $\alpha$, with the signed $h_0=1-2\theta_1\theta_3/(3\theta_2^2)$: $\theta_1[1+c_\alpha h_0\sqrt{2\theta_2}/\theta_1+\theta_2h_0(h_0-1)/\theta_1^2]^{1/h_0}$. For $h_0<0$, $(Q/\theta_1)^{h_0}$ decreases with Q, so the upper quantile of Q is the lower quantile of the approximating normal (Nomikos & MacGregor 1995, appendix B); the limit is continuous through $h_0=0$. Everything runs at one power-of-two scale and is rescaled at the end, so the moments cannot overflow or underflow, and scaling X by $2^s$ scales Q and the UCL by exactly $4^s$.

### Appropriate uses

Wide matrices are supported. For $n$ rows and $p$ columns, choose $1\le k\le p$ with $k<n$. This procedure fits and scores the same rows. For separate reference and query spectra use [PCA monitoring](diagnostics_pca_monitor.md).

### Limits and validation

At small tail probabilities the Jackson–Mudholkar limit can be much too high. The `specproc` preset uses the limiting formula for $|h_0|<0.001$ as in specProc 0.9.0. The default uses it only at zero. When no residual direction is resolved ($k=p$, constant X, or numerical rank at most $k$), Q and the UCL are exactly 0, a documented state rather than a measurement; Q values at or below $(16\max(n,p)\,\varepsilon\,\sigma_1)^2$ are rounding noise. Values that are not representable, or a non-positive Jackson–Mudholkar base, return `N4M_ERR_NUMERICAL_FAILURE`: the approximation then has no $\alpha$-quantile. The base is always positive when $h_0c_\alpha\ge0$, and when $h_0<0$ with $\alpha\ge1-\Phi(\sqrt2)\approx0.0786$; it can be non-positive for $h_0>0$ with $\alpha>0.5$, or for $h_0<0$ with a smaller $\alpha$ (uneven residual spectra, e.g. one residual eigenvalue 36.5 next to 159 equal to 1 at $\alpha=0.01$). The normal-quantile approximation has a relative error of about $1.15\times10^{-9}$. The Jackson–Mudholkar approximation can be poor for small samples, nonnormal residuals, or near-degenerate residual eigenvalues.

### Implementation

`n4m.outlier_detection.q_residuals` wraps `n4m_outlier_detection_q_residuals`; reconstruction and the moment-based UCL are in `cpp/src/core/utilities/q_residuals.c`.

### Sources and provenance

https://doi.org/10.1080/00401706.1979.10489779; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/utilities/q_residuals.c

## Qualification

Primary reference: specProc::q_residuals 0.9.0.
Fit centered unscaled PCA, pass newdata=X and set method=jackson and conf_level=1-alpha. The tested domain has a resolved residual space and lies outside the package's near-zero h0 branch.

[Package source or manual](https://christiangoueguel.com/specProc/reference/q_residuals.html)

Per-row squared reconstruction errors and the Jackson–Mudholkar limit.

3 CLI fixtures passed (maximum absolute difference 6.395e-14, maximum relative difference 4.869e-15 for nonzero reference terms). Elementwise budget 1e-12 + 1e-10 × |reference|.
`benchmarks/cross_binding/tests/test_published_diagnostics.py:test_published_diagnostic`


_See also_: [methods index](index.md).