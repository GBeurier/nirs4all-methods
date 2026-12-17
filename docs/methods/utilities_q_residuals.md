# `q_residuals` — n4m.outlier_detection.q_residuals

_Namespace_: **`n4m.outlier_detection`** · _Fully-qualified_: `n4m.outlier_detection.q_residuals` · _Catalog id_: `utilities.q_residuals`

## API surface

**C ABI (ABI 2):** [`n4m_outlier_detection_q_residuals`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/outlier_detection.h#L176). Use the linked public header for the exact signature, configuration, and result handles.

**Python (verified public re-export):** `from n4m.outlier_detection import q_residuals`

**Signature:** [`q_residuals(X, n_components: int = 5, alpha: float = 0.05)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/_impl/native.py#L10752)

**R** · [Usage example](https://methods.nirs4all.org/methods/utilities_q_residuals.html#panel-r) · [Binding source](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L2119)

**MATLAB / Octave** · [Usage example](https://methods.nirs4all.org/methods/utilities_q_residuals.html#panel-matlab) · [Binding source](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/procedure.m)

### Parameters

| Name | Type | Default |
|---|---|---|
| `X` | `—` | `required` |
| `n_components` | `int` | `5` |
| `alpha` | `float` | `0.05` |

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

Detecting observations whose variation lies outside a retained PCA subspace, complementing score-space Hotelling T².

### Limits and validation

The implementation requires `rows >= cols` and fits/scores the same matrix. When no residual direction is resolved ($k=p$, constant X, or numerical rank at most $k$), Q and the UCL are exactly 0, a documented state rather than a measurement; Q values at or below $(16\max(n,p)\,\varepsilon\,\sigma_1)^2$ are rounding noise. Values that are not representable, or a non-positive Jackson–Mudholkar base, return `N4M_ERR_NUMERICAL_FAILURE`: the approximation then has no $\alpha$-quantile. The base is always positive when $h_0c_\alpha\ge0$, and when $h_0<0$ with $\alpha\ge1-\Phi(\sqrt2)\approx0.0786$; it can be non-positive for $h_0>0$ with $\alpha>0.5$, or for $h_0<0$ with a smaller $\alpha$ (uneven residual spectra, e.g. one residual eigenvalue 36.5 next to 159 equal to 1 at $\alpha=0.01$). The normal-quantile approximation has a relative error of about $1.15\times10^{-9}$. The Jackson–Mudholkar approximation can be poor for small samples, nonnormal residuals, or near-degenerate residual eigenvalues.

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