# `linear_shap` — n4m.explain.linear_shap

_Namespace_: **`n4m.explain`** · _Fully-qualified_: `n4m.explain.linear_shap` · _Catalog id_: `diagnostics.explain.linear_shap`

## API surface

**C ABI (ABI 2):** [`n4m_estimator_explain_linear_v1`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/explain.h#L251) · [`n4m_role_pipeline_explain_linear_v1`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/explain.h#L261) · [`n4m_explain_linear_v1`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/explain.h#L233). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`linear_shap(X: ArrayLike, coefficients: ArrayLike, *, reference: ArrayLike, intercept: ArrayLike | None = None, feature_group: ArrayLike | None = None, n_groups: int | None = None)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/explain.py#L492).

```python
from n4m.explain import linear_shap

result = linear_shap(X, coefficients, reference=reference, intercept=intercept)
```

Use spectra X, the fitted feature-by-output coefficient matrix, a reference spectrum and one intercept per output.

**R (source-verified):** [`linear_shap(x, coefficients, reference, intercept = NULL, feature_group = NULL, n_groups = if (is.null(feature_group)) ncol(x) else max(feature_group) + 1)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/diagnostic_statistics.R).

```r
library(n4m)
result <- linear_shap(X, coefficients, reference, intercept)
```

Use one row per spectrum, a coefficient matrix with one row per feature, a reference spectrum and one intercept per output.

**MATLAB / Octave (source-verified):** [`n4m.linear_shap(x, coefficients, reference, intercept, feature_group, n_groups)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/linear_shap.m).

```matlab
addpath('bindings/matlab');
result = n4m.linear_shap(X, coefficients, reference, intercept);
```

Use one row per spectrum, a coefficient matrix with one row per feature, a reference spectrum and one intercept per output.

**JavaScript / WASM (source-verified):** [`linearShap({ X, coefficients, reference, intercept })`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/explain.ts).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const result = n4m.linearShap({ X, coefficients, reference, intercept });
```

Use matrices with rows, cols and a row-major Float64Array named data. Use spectra X, the fitted feature-by-output coefficient matrix, a reference spectrum and one intercept per output. Supply reference and intercept as Float64Array vectors.

**Rust (source-verified):** [`n4m::explain::linear_shap`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/rust/n4m/src/explain.rs).

```rust
use n4m::explain::linear_shap;
use n4m::Context;

let ctx = Context::new()?;
let result = linear_shap(&ctx, x, coefficients, &reference, Some(&intercept), None)?;
```

Use MatrixRef views for x and the feature-by-output coefficients. Supply one reference value per feature and one intercept per output.

### Parameters

This table gives the parameters of the Python function `linear_shap`.

| Name | Type | Default |
|------|------|---------|
| `X` | `ArrayLike` | `required` |
| `coefficients` | `ArrayLike` | `required` |
| `reference` | `ArrayLike` | `required` |
| `intercept` | `ArrayLike \| None` | `None` |
| `feature_group` | `ArrayLike \| None` | `None` |
| `n_groups` | `int \| None` | `None` |

## Explanations

### Bibliographic source

Lundberg and Lee (2017), A Unified Approach to Interpreting Model Predictions, Advances in Neural Information Processing Systems 30 (Corollary 1, Linear SHAP under input feature independence), https://proceedings.neurips.cc/paper/2017/hash/8a20a8621978632d76c43dfd28b67767-Abstract.html and https://arxiv.org/abs/1705.07874 (the paper has no DOI; title, authors and volume were checked against the proceedings record and the corollary against the arXiv text). The interventional value function follows Janzing, Minorics and Bloebaum (2020), Feature relevance quantification in explainable AI: A causal problem, Proceedings of the Twenty Third International Conference on Artificial Intelligence and Statistics, PMLR 108, 2907-2916, https://proceedings.mlr.press/v108/janzing20a.html.

Reference implementations: `shap.LinearExplainer` 0.51.0, the authors' package, cited as Lundberg and Lee (2017) above; scikit-learn 1.9.1 Ridge for the explained model, Pedregosa et al. (2011), Scikit-learn: Machine Learning in Python, Journal of Machine Learning Research 12, 2825-2830, https://jmlr.org/papers/v12/pedregosa11a.html.

### Mathematical principle

For an affine model $f(z)=z\cdot B+c$ with coefficients B (features by outputs) expressed in the explained space and a reference vector r of background column means, the attribution of group g to output o is $\sum_{j\in g}B_{jo}(x_j-r_j)$ and the expected value is $r\cdot B_{:,o}+c_o$. Because the model is additive, this equals exact interventional SHAP against the background, and group sums are exact group Shapley values; attributions plus the expected value reproduce the prediction. Without a feature-to-group map every feature is its own group; the optional predictions output is $z\cdot B+c$ itself.

### Appropriate uses

Exact, evaluation-free explanations of PLS, PCR, Ridge and any linear pipeline whose coefficients and intercept are expressed in the space being explained, per wavelength or over spectral groups, and as an oracle for sampled model-agnostic estimators.

### Limits and validation

Valid only when the supplied coefficients represent the explained function in the explained space; coefficients of a terminal estimator after preprocessing explain the transformed features, not raw spectra. Interventional attributions ignore feature correlation, so strongly collinear wavelengths can receive large opposing values. The reference is caller supplied; inputs, coefficients, intercept and reference must be finite.

Reference implementations and parity. Primary: `shap.LinearExplainer` 0.51.0 with `feature_perturbation='interventional'` (the authors' code, deterministic; multi-output coefficients passed as an (n_outputs, n_features) array). Three cells (one output, three outputs, a fitted scikit-learn Ridge model) agree with a maximum absolute difference of 8.9e-16 and a maximum relative difference of 7.5e-15, inside the budget |native - reference| <= 1e-12 + 1e-10 |reference|. `feature_perturbation='correlation_dependent'` is a different estimator and differs by up to 1.0 absolute on the one outside-domain cell (one output, 50 background rows); it is not claimed. Secondary: independent affine contributions from background column means (NumPy), equivalent (campaign record, the former primary, kept as an analytic control). The catalog profile `interventional_affine_shap_v1` compares Ridge and PLSRegression models with the installed shap at 1e-10. No decision is pending for this method. Reproduce with `python -m benchmarks.cross_binding.model_references.run --library build/dev-release/cpp/src/libn4m.so --out <dir> --only diagnostics.explain.linear_shap`.

### Implementation

A dependency-free C++17 kernel behind n4m_explain_linear_v1 (since ABI 2.23.0) accepts strided F64 views, an optional feature-to-group map and caller-owned output buffers, and returns attributions (rows by groups by outputs), expected values and optional predictions; there are no tuning parameters, and the intercept defaults to zero. Python n4m.explain.linear_shap (keyword `reference`, optional `intercept`, `feature_group`, `n_groups`) and JavaScript linearShap marshal the ABI. Tests check agreement with permutation SHAP and the group game, and compare Ridge and PLSRegression against the installed shap LinearExplainer.

### Sources and provenance

https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/explain.h; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/explain/linear_shap.cpp; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/explain/explain_common.cpp; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/c_api/c_api_explain.cpp; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/tests/test_explain.cpp; https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/tests/test_explain.py; https://github.com/GBeurier/nirs4all-methods/blob/main/docs/EXPLAIN.md

## Catalog note

Exact interventional SHAP of an affine model against background column means: the attribution of a feature group is the sum over its features of the coefficient times the deviation from the reference, and the expected value is the reference times the coefficients plus the intercept; group sums are exact group Shapley values. The primary reference is shap.LinearExplainer 0.51.0 (the authors' implementation, interventional), which agrees to 8.9e-16 absolute on three cells; the correlation-dependent estimator of the package is a different method and is not claimed. An independent NumPy restatement of the affine contributions is kept as an equivalent secondary.


_See also_: [methods index](index.md).